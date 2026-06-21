import React from 'react';
import { PenTool } from 'lucide-react';

interface HeroSectionProps {
  onSuggestClick: (query: string) => void;
}

const SUGGESTIONS = [
  "What is the main theme of Gitanjali?",
  "What were Tagore's views on nationalism?",
  "Explain his educational philosophy."
];

export const HeroSection: React.FC<HeroSectionProps> = ({ onSuggestClick }) => {
  return (
    <div className="flex flex-col items-center justify-center text-center pt-8 pb-4 px-4 w-full max-w-2xl mx-auto">
      <div className="w-20 h-20 bg-[#6B5640]/10 rounded-full flex items-center justify-center mb-6 border border-[#A67C52]/30 text-[#3D2F1C]">
        <PenTool size={32} />
      </div>
      
      <h1 className="text-4xl md:text-5xl font-serif text-[#3D2F1C] mb-4">
        ThakuRAG
      </h1>
      
      <p className="text-lg text-[#6B5640] font-sans mb-8 leading-relaxed max-w-lg">
        Explore the writings, philosophy, and works of Rabindranath Tagore through retrieval-augmented AI.
      </p>

      <div className="flex flex-wrap gap-2 justify-center">
        {SUGGESTIONS.map((suggest, i) => (
          <button
            key={i}
            onClick={() => onSuggestClick(suggest)}
            className="px-4 py-2 bg-white/50 border border-[#A67C52]/20 rounded-full text-sm text-[#3D2F1C] 
                       hover:bg-[#A67C52]/10 transition-colors shadow-sm cursor-pointer"
          >
            {suggest}
          </button>
        ))}
      </div>
    </div>
  );
};
