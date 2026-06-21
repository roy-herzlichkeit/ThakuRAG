import type { SourceReference } from '../types';

interface SourceCardProps {
  source: SourceReference;
  index: number;
}

export default function SourceCard({ source, index }: SourceCardProps) {
  return (
    <div
      className="inline-flex items-center gap-2 px-3 py-1.5 rounded-md text-xs transition-shadow duration-200"
      style={{
        fontFamily: 'Inter, sans-serif',
        backgroundColor: 'rgba(166, 124, 82, 0.07)',
        border: '1px solid rgba(166, 124, 82, 0.12)',
        color: '#6B5640',
      }}
      onMouseEnter={e => {
        e.currentTarget.style.boxShadow = '0 2px 6px rgba(61, 47, 28, 0.08)';
      }}
      onMouseLeave={e => {
        e.currentTarget.style.boxShadow = 'none';
      }}
    >
      <span
        className="w-4 h-4 rounded-full flex items-center justify-center text-[10px] shrink-0"
        style={{
          backgroundColor: 'rgba(166, 124, 82, 0.15)',
          color: '#A67C52',
          fontWeight: 600,
        }}
      >
        {index + 1}
      </span>
      <span className="font-medium" style={{ color: '#3D2F1C' }}>
        {source.book}
      </span>
      <span style={{ color: '#A67C52' }}>·</span>
      <span>{source.section}</span>
    </div>
  );
}
