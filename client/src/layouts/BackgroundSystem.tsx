import React from 'react';

const BENGALI_CHARS = ['অ', 'আ', 'ই', 'ঈ', 'ক', 'খ', 'গ', 'চ', 'ট', 'ত', 'ন', 'ম', 'র', 'ল', 'শ'];

// Pre-generate static positions to avoid layout shifts on re-renders
const charPositions = Array.from({ length: 25 }).map((_, i) => {
  return {
    char: BENGALI_CHARS[i % BENGALI_CHARS.length],
    top: `${Math.random() * 90}%`,
    left: `${Math.random() * 90}%`,
    fontSize: `${Math.random() * 4 + 2}rem`,
    rotation: `${Math.random() * 40 - 20}deg`,
  };
});

export const BackgroundSystem: React.FC = () => {
  return (
    <div className="fixed inset-0 pointer-events-none -z-10 overflow-hidden">
      {/* Layer 1: Parchment Base */}
      <div className="absolute inset-0 bg-[#F8F4EC] opacity-100 mix-blend-multiply"></div>
      
      {/* Layer 2: Bengali Field */}
      <div className="absolute inset-0">
        {charPositions.map((item, index) => (
          <span
            key={index}
            className="bengali-letter absolute text-[#3D2F1C] opacity-[0.03]"
            style={{
              top: item.top,
              left: item.left,
              fontSize: item.fontSize,
              transform: `rotate(${item.rotation})`,
              fontFamily: 'Noto Serif Bengali, serif',
            }}
            aria-hidden="true"
          >
            {item.char}
          </span>
        ))}
      </div>

      {/* Layer 3: Soft radial lighting */}
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,_var(--tw-gradient-stops))] from-white/30 via-transparent to-transparent opacity-80"></div>
    </div>
  );
};
