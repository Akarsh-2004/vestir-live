import sqlite3
import os

def migrate_wardrobe_db(db_path: str = None):
    """Apply idempotent migrations for the wardrobe database.
    Adds columns `aligned_image_path` and `composer_category` to `wardrobe_items`
    and `scene_type` to `jobs` if they do not exist.
    """
    if db_path is None:
        # default location from settings (assumes settings.base_dir defined elsewhere)
        from pipeline_next import config
        db_path = os.path.join(config.settings.base_dir, "wardrobe.db")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    # Helper to check column existence
    def column_exists(table, column):
        cur.execute(f"PRAGMA table_info({table})")
        cols = [row[1] for row in cur.fetchall()]
        return column in cols
    # Migrate wardrobe_items
    if not column_exists('wardrobe_items', 'aligned_image_path'):
        cur.execute('ALTER TABLE wardrobe_items ADD COLUMN aligned_image_path TEXT')
    if not column_exists('wardrobe_items', 'composer_category'):
        cur.execute('ALTER TABLE wardrobe_items ADD COLUMN composer_category TEXT')
    # Migrate jobs
    if not column_exists('jobs', 'scene_type'):
        cur.execute('ALTER TABLE jobs ADD COLUMN scene_type TEXT')
    conn.commit()
    conn.close()

if __name__ == "__main__":
    migrate_wardrobe_db()
    print('Wardrobe DB migration complete')

