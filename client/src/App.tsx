
import { BackgroundSystem } from './layouts/BackgroundSystem';
import { Navbar } from './components/Navbar';
import { HeroSection } from './components/HeroSection';
import { ChatInterface } from './features/chat/ChatInterface';
import { ChatInputForm } from './features/chat/ChatInputForm';
import { useChat } from './hooks/useChat';

function App() {
  const { messages, isLoading, sendMessage } = useChat();

  const handleSuggestClick = (query: string) => {
    sendMessage(query);
  };

  return (
    <div className="min-h-screen flex flex-col font-sans text-[#1A1A1A] selection:bg-[#A67C52]/30">
      <BackgroundSystem />
      <Navbar />
      
      <main className="flex-1 flex flex-col relative w-full h-full overflow-y-auto">
        {messages.length === 0 ? (
          <div className="flex-1 flex items-center justify-center pt-8 md:pt-16 pb-32">
            <HeroSection onSuggestClick={handleSuggestClick} />
          </div>
        ) : (
          <div className="pt-8">
            <ChatInterface messages={messages} isLoading={isLoading} />
          </div>
        )}
      </main>

      <div className="fixed bottom-0 left-0 right-0 p-4 md:p-6 bg-gradient-to-t from-[#F8F4EC] via-[#F8F4EC]/90 to-transparent pointer-events-none">
        <div className="pointer-events-auto">
          <ChatInputForm onSend={sendMessage} isLoading={isLoading} />
        </div>
      </div>
    </div>
  );
}

export default App;
