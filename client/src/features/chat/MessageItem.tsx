
import ReactMarkdown from 'react-markdown';
import type { SourceReference } from '../../types/api';
import { BookOpen } from 'lucide-react';

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources?: SourceReference[];
}

interface MessageItemProps {
  message: Message;
}

export const MessageItem = ({ message }: MessageItemProps) => {
  const isUser = message.role === 'user';

  return (
    <div className={`flex w-full ${isUser ? 'justify-end' : 'justify-start'} mb-6`}>
      <div 
        className={`max-w-[85%] sm:max-w-[75%] rounded-2xl px-5 py-4 ${
          isUser 
            ? 'bg-[#3D2F1C] text-[#F8F4EC]' 
            : 'bg-white shadow-[0_2px_10px_rgba(61,47,28,0.04)] border border-[#A67C52]/10 text-[#1A1A1A]'
        }`}
      >
        <div className={`prose prose-sm md:prose-base max-w-none ${isUser ? 'prose-invert text-current' : 'text-[#1A1A1A]'}`}>
          {isUser ? (
            <p className="m-0 leading-relaxed font-sans">{message.content}</p>
          ) : (
            <div className="font-sans leading-relaxed text-[#1A1A1A]">
              <ReactMarkdown>{message.content}</ReactMarkdown>
            </div>
          )}
        </div>
        
        {/* Sources */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <div className="mt-4 pt-4 border-t border-[#A67C52]/20 flex flex-col gap-2">
            <span className="text-xs uppercase tracking-wider text-[#6B5640] font-medium flex items-center gap-1">
              <BookOpen size={12} />
              Sources
            </span>
            <div className="flex flex-wrap gap-2">
              {message.sources.map((src, i) => (
                <div key={i} className="inline-flex items-center px-2 py-1 rounded bg-[#F8F4EC] border border-[#A67C52]/20 text-xs text-[#3D2F1C]">
                  <span className="font-serif italic mr-1">{src.book}</span> 
                  <span className="opacity-60 text-[10px] uppercase">| {src.section}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
