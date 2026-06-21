import { motion } from 'framer-motion';

export default function LoadingIndicator() {
  return (
    <div className="flex items-center gap-3 px-5 py-4">
      <div
        className="w-7 h-7 rounded-full flex items-center justify-center text-xs shrink-0"
        style={{
          backgroundColor: 'rgba(166, 124, 82, 0.12)',
          fontFamily: '"Noto Serif Bengali", serif',
          color: '#A67C52',
        }}
      >
        ঠ
      </div>
      <div className="flex items-center gap-1.5 py-2">
        {[0, 1, 2].map(i => (
          <motion.span
            key={i}
            className="block w-2 h-2 rounded-full"
            style={{ backgroundColor: '#A67C52' }}
            animate={{
              opacity: [0.3, 1, 0.3],
              scale: [0.85, 1, 0.85],
            }}
            transition={{
              duration: 1.2,
              repeat: Infinity,
              delay: i * 0.2,
              ease: 'easeInOut',
            }}
          />
        ))}
      </div>
    </div>
  );
}
