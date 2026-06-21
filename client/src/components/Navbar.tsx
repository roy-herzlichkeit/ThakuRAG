import React from 'react';

export const Navbar: React.FC = () => {
  return (
    <nav className="sticky top-0 z-50 w-full backdrop-blur-md bg-[#F8F4EC]/80 border-b border-[#A67C52]/20">
      <div className="max-w-4xl mx-auto px-4 h-16 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <span className="font-serif text-2xl font-medium tracking-wide text-[#3D2F1C]">
            ঠাকুরRAG
          </span>
        </div>
        <div className="text-sm text-[#6B5640] tracking-wide uppercase font-medium">
          Rabindranath Tagore AI Archive
        </div>
      </div>
    </nav>
  );
};
