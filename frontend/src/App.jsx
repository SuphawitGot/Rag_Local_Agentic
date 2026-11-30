import AdminPage from './pages/AdminPage';
import ChatPage from './pages/ChatPage';

// One website, two pages: /admin manages files and projects (login), everything else asks questions.
export default function App() {
  return window.location.pathname.replace(/\/+$/, '') === '/admin' ? <AdminPage /> : <ChatPage />;
}
