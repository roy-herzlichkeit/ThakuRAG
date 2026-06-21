import React from 'react';

export const LoadingIndicator: React.FC = () => {
  return (
    <div className="flex w-full justify-start mb-6">
      <div className="max-w-[75%] rounded-2xl px-5 py-4 bg-white shadow-[0_2px_10px_rgba(61,47,28,0.04)] border border-[#A67C52]/10 flex items-center gap-2">
        <span className="w-2 h-2 rounded-full bg-[#A67C52]/40 animate-pulse"></span>
        <span className="w-2 h-2 rounded-full bg-[#A67C52]/60 animate-pulse" style={{ animationDelay: '150ms' }}></span>
        <span className="w-2 h-2 rounded-full bg-[#A67C52]/80 animate-pulse" style={{ animationDelay: '300ms' }}></span>
      </div>
    </div>
  );
};
