import React, { useState } from 'react';
import { SendHorizontal } from 'lucide-react';

interface ChatInputFormProps {
  onSend: (query: string) => void;
  isLoading: boolean;
}

export const ChatInputForm: React.FC<ChatInputFormProps> = ({ onSend, isLoading }) => {
  const [input, setInput] = useState('');

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (input.trim() && !isLoading) {
      onSend(input.trim());
      setInput('');
    }
  };

  return (
    <form 
      onSubmit={handleSubmit} 
      className="relative flex items-center w-full max-w-3xl mx-auto bg-white rounded-full shadow-[0_4px_20px_rgba(61,47,28,0.06)] border border-[#A67C52]/20"
    >
      <input
        type="text"
        value={input}
        onChange={(e) => setInput(e.target.value)}
        placeholder="Ask about Tagore's philosophy, poems, or stories..."
        className="flex-1 bg-transparent px-6 py-4 outline-none text-[#1A1A1A] placeholder:text-[#6B5640]/50 font-sans"
        disabled={isLoading}
      />
      <button
        type="submit"
        disabled={!input.trim() || isLoading}
        className="mr-2 p-2.5 rounded-full bg-[#3D2F1C] text-[#F8F4EC] hover:bg-[#6B5640] transition-colors disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center"
      >
        <SendHorizontal size={20} />
      </button>
    </form>
  );
};
