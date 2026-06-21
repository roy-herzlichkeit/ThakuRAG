const BENGALI_GLYPHS = [
  { char: 'অ', top: '5%', left: '3%', size: '180px', opacity: 0.04 },
  { char: 'আ', top: '15%', right: '5%', size: '140px', opacity: 0.03 },
  { char: 'ই', top: '35%', left: '8%', size: '120px', opacity: 0.05 },
  { char: 'ক', top: '55%', right: '10%', size: '160px', opacity: 0.035 },
  { char: 'খ', top: '75%', left: '4%', size: '100px', opacity: 0.04 },
  { char: 'গ', top: '85%', right: '3%', size: '130px', opacity: 0.03 },
  { char: 'ত', top: '25%', left: '85%', size: '110px', opacity: 0.045 },
  { char: 'ন', top: '45%', left: '2%', size: '150px', opacity: 0.03 },
  { char: 'ম', top: '65%', right: '15%', size: '90px', opacity: 0.05 },
  { char: 'র', top: '10%', left: '45%', size: '100px', opacity: 0.035 },
  { char: 'ল', top: '50%', left: '50%', size: '170px', opacity: 0.025 },
  { char: 'শ', top: '80%', left: '40%', size: '110px', opacity: 0.04 },
  { char: 'চ', top: '40%', right: '25%', size: '95px', opacity: 0.045 },
  { char: 'ট', top: '70%', left: '25%', size: '130px', opacity: 0.03 },
  { char: 'ঈ', top: '20%', left: '60%', size: '85px', opacity: 0.04 },
];

export default function BengaliBackground() {
  return (
    <div
      className="fixed inset-0 overflow-hidden pointer-events-none"
      style={{ zIndex: 0 }}
      aria-hidden="true"
    >
      {/* Layer 1: Parchment base */}
      <div
        className="absolute inset-0"
        style={{
          backgroundColor: '#F8F4EC',
          backgroundImage: `url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noise)' opacity='0.03'/%3E%3C/svg%3E")`,
        }}
      />

      {/* Layer 2: Bengali characters */}
      {BENGALI_GLYPHS.map((glyph, i) => (
        <span
          key={i}
          className="absolute select-none"
          style={{
            fontFamily: '"Noto Serif Bengali", serif',
            fontSize: glyph.size,
            color: '#3D2F1C',
            opacity: glyph.opacity,
            top: glyph.top,
            left: glyph.left,
            right: (glyph as any).right,
            lineHeight: 1,
            transform: 'translateZ(0)',
          }}
        >
          {glyph.char}
        </span>
      ))}

      {/* Layer 3: Radial warm lighting */}
      <div
        className="absolute inset-0"
        style={{
          background: 'radial-gradient(ellipse at 50% 25%, rgba(166,124,82,0.07) 0%, transparent 65%)',
        }}
      />
    </div>
  );
}
