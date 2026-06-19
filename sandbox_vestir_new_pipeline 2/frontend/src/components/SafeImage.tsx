import React, { useState } from 'react';

interface Props {
  src: string;
  alt: string;
  fallback?: React.ReactNode;
  className?: string;
}

export function SafeImage({ src, alt, fallback, className }: Props) {
  const [failed, setFailed] = useState(false);
  if (failed || !src) return <>{fallback || <div className={className} style={{background:'#eee', minWidth:100, minHeight:100}} />}</>;
  return <img src={src} alt={alt} className={className} onError={() => setFailed(true)} />;
}
