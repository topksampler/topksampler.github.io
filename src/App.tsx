import AboutPage from './components/AboutPage';
import HomePage from './components/HomePage';
import ReadingPage from './components/ReadingPage';
import { loadPosts } from './utils/contentLoader';

const posts = loadPosts();

function App({ path }: { path: string }) {
  const post = posts.find(p => path === `/post/${p.id}/`);
  if (post) {
    const related = posts.filter(p => p.category === post.category);
    const index = related.indexOf(post);
    return <ReadingPage post={post} prevPost={related[index + 1]} nextPost={related[index - 1]} />;
  }
  if (path === '/about/') return <AboutPage posts={posts.filter(post => post.category === 'technical').slice(0, 3)} />;
  if (path === '/') return <HomePage posts={posts} />;
  return <main><h1>Page not found</h1><a href="/">Return to Caffeine Brain</a></main>;
}

export default App;
