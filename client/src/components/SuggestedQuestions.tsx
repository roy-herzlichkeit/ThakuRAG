import { motion } from 'framer-motion';

const SUGGESTIONS = [
  'What is the central message of Gitanjali?',
  'How does Tagore critique nationalism?',
  'Describe the imagery of nature in Sadhana.',
  'What are the themes in The Home and the World?',
];

interface SuggestedQuestionsProps {
  onSelect: (question: string) => void;
  disabled?: boolean;
}

export default function SuggestedQuestions({ onSelect, disabled }: SuggestedQuestionsProps) {
  return (
    <motion.div
      className="flex flex-wrap justify-center gap-2 px-4 pb-6"
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.15, ease: 'easeOut' }}
    >
      {SUGGESTIONS.map((question) => (
        <button
          key={question}
          onClick={() => !disabled && onSelect(question)}
          disabled={disabled}
          className="px-3.5 py-2 rounded-lg text-sm transition-all duration-200 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
          style={{
            fontFamily: 'Inter, sans-serif',
            color: '#3D2F1C',
            backgroundColor: 'rgba(166, 124, 82, 0.08)',
            border: '1px solid rgba(166, 124, 82, 0.15)',
          }}
          onMouseEnter={e => {
            if (!disabled) {
              e.currentTarget.style.backgroundColor = 'rgba(166, 124, 82, 0.15)';
              e.currentTarget.style.borderColor = 'rgba(166, 124, 82, 0.3)';
              e.currentTarget.style.boxShadow = '0 2px 8px rgba(61, 47, 28, 0.08)';
            }
          }}
          onMouseLeave={e => {
            e.currentTarget.style.backgroundColor = 'rgba(166, 124, 82, 0.08)';
            e.currentTarget.style.borderColor = 'rgba(166, 124, 82, 0.15)';
            e.currentTarget.style.boxShadow = 'none';
          }}
        >
          {question}
        </button>
      ))}
    </motion.div>
  );
}
