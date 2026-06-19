import sqlite3
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Any, List, Optional
from pipeline_next.config import settings
from pipeline_next.database.models import (
    CREATE_ITEMS_TABLE_SQL,
    CREATE_JOBS_TABLE_SQL,
    MIGRATION_COLUMNS,
)

@contextmanager
def get_db_connection():
    """Context manager for SQLite database connection."""
    db_path = settings.sqlite_db_path
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _apply_migrations(cursor: sqlite3.Cursor) -> None:
    """Idempotently add any columns introduced after the initial schema."""
    for table, column, ddl in MIGRATION_COLUMNS:
        cursor.execute(f"PRAGMA table_info({table})")
        existing = {row[1] for row in cursor.fetchall()}
        if column not in existing:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def init_db():
    """Initializes the database schema if tables do not exist."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(CREATE_ITEMS_TABLE_SQL)
        cursor.execute(CREATE_JOBS_TABLE_SQL)
        _apply_migrations(cursor)
        conn.commit()

# --- Job Operations ---

def create_job(
    job_id: str,
    status: str,
    scene_type: Optional[str] = None,
    original_image_path: Optional[str] = None,
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = None,
) -> None:
    """Creates a new background processing job record."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO jobs (job_id, status, scene_type, original_image_path, user_id, wardrobe_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (job_id, status, scene_type, original_image_path, user_id, wardrobe_id or "main"),
        )
        conn.commit()

def update_job(
    job_id: str,
    status: str,
    scene_type: Optional[str] = None,
    detected_items: Optional[List[Dict[str, Any]]] = None,
    result: Optional[List[Dict[str, Any]]] = None,
    error: Optional[str] = None
) -> None:
    """Updates status, scene_type, results, or error for an existing job."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        # Build dynamic update query
        fields = ["status = ?"]
        params = [status]
        
        if scene_type is not None:
            fields.append("scene_type = ?")
            params.append(scene_type)
        if detected_items is not None:
            fields.append("detected_items = ?")
            params.append(json.dumps(detected_items))
        if result is not None:
            fields.append("result = ?")
            params.append(json.dumps(result))
        if error is not None:
            fields.append("error = ?")
            params.append(error)
            
        params.append(job_id)
        query = f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?"
        
        cursor.execute(query, tuple(params))
        conn.commit()

def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a background processing job by ID."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        row = cursor.fetchone()
        if not row:
            return None
        
        data = dict(row)
        if data.get("detected_items"):
            data["detected_items"] = json.loads(data["detected_items"])
        if data.get("result"):
            data["result"] = json.loads(data["result"])
        return data

# --- Wardrobe Item Operations ---

def _row_to_item(data: Dict[str, Any]) -> Dict[str, Any]:
    data["pairing_suggestions"] = (
        json.loads(data["pairing_suggestions"]) if data.get("pairing_suggestions") else []
    )
    data["colors"] = json.loads(data["colors"]) if data.get("colors") else []
    data["tags"] = json.loads(data["tags"]) if data.get("tags") else []
    if data.get("advanced_tags"):
        data["advanced_tags"] = json.loads(data["advanced_tags"])
    return data


def apply_job_scope(item_data: Dict[str, Any], job_id: Optional[str]) -> Dict[str, Any]:
    """Copy user_id / wardrobe_id from a job row onto an item payload."""
    if not job_id:
        return item_data
    job = get_job(job_id)
    if not job:
        return item_data
    if job.get("user_id"):
        item_data["user_id"] = job["user_id"]
    if job.get("wardrobe_id"):
        item_data["wardrobe_id"] = job["wardrobe_id"]
    return item_data


def _wardrobe_filters(
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if user_id:
        clauses.append("user_id = ?")
        params.append(user_id)
    if wardrobe_id:
        clauses.append("(wardrobe_id = ? OR wardrobe_id IS NULL)")
        params.append(wardrobe_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params


def insert_wardrobe_item(item_id: str, item_data: Dict[str, Any]) -> None:
    """Inserts a fully processed wardrobe item into the database and, when
    possible, generates the 1024x1024 Outfit Composer alignment PNG."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO wardrobe_items (
                id, garment_type, fit, material, construction, pattern, subtype, brand,
                style, occasion, season, archetype, layering_role, pairing_suggestions,
                colors, tags, image_path, scene_type, advanced_tags, source_job_id,
                user_id, wardrobe_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item_id,
                item_data.get("garment_type", "unknown"),
                item_data.get("fit"),
                item_data.get("material"),
                item_data.get("construction"),
                item_data.get("pattern"),
                item_data.get("subtype"),
                item_data.get("brand"),
                item_data.get("style"),
                item_data.get("occasion"),
                item_data.get("season"),
                item_data.get("archetype"),
                item_data.get("layering_role"),
                json.dumps(item_data.get("pairing_suggestions", [])),
                json.dumps(item_data.get("colors", [])),
                json.dumps(item_data.get("tags", [])),
                item_data.get("image_path"),
                item_data.get("scene_type"),
                json.dumps(item_data.get("advanced_tags")) if item_data.get("advanced_tags") else None,
                item_data.get("source_job_id"),
                item_data.get("user_id"),
                item_data.get("wardrobe_id") or "main",
            )
        )
        conn.commit()

    # Best-effort composer alignment - never fail ingest if Pillow choke.
    try:
        from pipeline_next.composer.alignment import align_item, aligned_relative_path

        composable = dict(item_data)
        composable["id"] = item_id
        result = align_item(composable)
        if result is not None:
            _, category = result
            update_wardrobe_item_alignment(item_id, aligned_relative_path(item_id), category)
    except Exception as exc:  # noqa: BLE001 - alignment is a non-fatal post-process
        print(f"[composer] alignment skipped for {item_id}: {exc}")


def update_wardrobe_item_image_path(item_id: str, image_path: str) -> None:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE wardrobe_items SET image_path = ? WHERE id = ?",
            (image_path, item_id),
        )
        conn.commit()


def update_wardrobe_item_category(
    item_id: str,
    garment_type: str,
    composer_category: str,
    subtype: str,
) -> None:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE wardrobe_items
            SET garment_type = ?, composer_category = ?, subtype = ?
            WHERE id = ?
            """,
            (garment_type, composer_category, subtype, item_id),
        )
        conn.commit()


def update_wardrobe_item_details(item_id: str, updates: Dict[str, Any]) -> None:
    """Persist user-edited wardrobe metadata (type, material, style, etc.)."""
    allowed_scalar = {
        "garment_type",
        "subtype",
        "brand",
        "material",
        "pattern",
        "fit",
        "style",
        "occasion",
        "season",
        "composer_category",
    }
    fields: list[str] = []
    params: list[Any] = []

    for key in allowed_scalar:
        if key not in updates:
            continue
        value = updates.get(key)
        if value is not None and str(value).strip() == "":
            value = None
        fields.append(f"{key} = ?")
        params.append(value)

    if "tags" in updates and updates["tags"] is not None:
        fields.append("tags = ?")
        params.append(json.dumps(list(updates["tags"])))

    if not fields:
        return

    params.append(item_id)
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            f"UPDATE wardrobe_items SET {', '.join(fields)} WHERE id = ?",
            tuple(params),
        )
        conn.commit()


def update_wardrobe_item_alignment(item_id: str, aligned_image_path: str, composer_category: str) -> None:
    """Persists the aligned PNG path + composer category for a wardrobe item."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE wardrobe_items SET aligned_image_path = ?, composer_category = ? WHERE id = ?",
            (aligned_image_path, composer_category, item_id),
        )
        conn.commit()

def get_wardrobe_item(item_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a wardrobe item by ID."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM wardrobe_items WHERE id = ?", (item_id,))
        row = cursor.fetchone()
        if not row:
            return None
        
        return _row_to_item(dict(row))

def get_all_jobs(user_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves all background processing jobs in reverse chronological order."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        if user_id:
            cursor.execute(
                "SELECT * FROM jobs WHERE user_id = ? OR user_id IS NULL ORDER BY created_at DESC LIMIT 50",
                (user_id,),
            )
        else:
            cursor.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 50")
        rows = cursor.fetchall()
        jobs = []
        for r in rows:
            data = dict(r)
            if data.get("detected_items"):
                data["detected_items"] = json.loads(data["detected_items"])
            if data.get("result"):
                data["result"] = json.loads(data["result"])
            jobs.append(data)
        return jobs

def get_all_wardrobe_items(
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieves wardrobe items, optionally scoped to a user and closet folder."""
    where, params = _wardrobe_filters(user_id, wardrobe_id)
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT * FROM wardrobe_items {where} ORDER BY created_at DESC",
            tuple(params),
        )
        return [_row_to_item(dict(r)) for r in cursor.fetchall()]


def delete_wardrobe_item(item_id: str, user_id: Optional[str] = None) -> bool:
    """Deletes a wardrobe item by ID (optionally scoped to owner)."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        if user_id:
            cursor.execute(
                "DELETE FROM wardrobe_items WHERE id = ? AND user_id = ?",
                (item_id, user_id),
            )
        else:
            cursor.execute("DELETE FROM wardrobe_items WHERE id = ?", (item_id,))
        conn.commit()
        return cursor.rowcount > 0


def delete_items_by_scene_type(scene_type: str) -> int:
    """Deletes all wardrobe items with a given scene_type. Returns count."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM wardrobe_items WHERE scene_type = ?", (scene_type,))
        conn.commit()
        return cursor.rowcount
