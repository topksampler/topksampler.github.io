import type { Post, PostCategory } from '../utils/contentLoader';
import SocialLinks from './SocialLinks';

interface HomePageProps {
    posts: Post[];
}

const HomePage = ({ posts }: HomePageProps) => {
    const asciiArt = `
   ██████╗ █████╗ ███████╗███████╗███████╗██╗███╗   ██╗███████╗
  ██╔════╝██╔══██╗██╔════╝██╔════╝██╔════╝██║████╗  ██║██╔════╝
  ██║     ███████║█████╗  █████╗  █████╗  ██║██╔██╗ ██║█████╗  
  ██║     ██╔══██║██╔══╝  ██╔══╝  ██╔══╝  ██║██║╚██╗██║██╔══╝  
  ╚██████╗██║  ██║██║     ██║     ███████╗██║██║ ╚████║███████╗
   ╚═════╝╚═╝  ╚═╝╚═╝     ╚═╝     ╚══════╝╚═╝╚═╝  ╚═══╝╚══════╝
                                                          
  ██████╗ ██████╗  █████╗ ██╗███╗   ██╗                        
  ██╔══██╗██╔══██╗██╔══██╗██║████╗  ██║                        
  ██████╔╝██████╔╝███████║██║██╔██╗ ██║                        
  ██╔══██╗██╔══██╗██╔══██║██║██║╚██╗██║                        
  ██████╔╝██║  ██║██║  ██║██║██║ ╚████║                        
  ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝╚═╝  ╚═══╝                        
`;

    const formatDate = (dateString: string) => {
        return new Date(dateString).toLocaleDateString('en-US', {
            timeZone: 'UTC',
            month: 'short',
            day: 'numeric',
            year: 'numeric'
        });
    };

    const ledgers: Array<{
        category: PostCategory;
        index: string;
        label: string;
        posts: Post[];
    }> = [
        {
            category: 'philosophy',
            index: '01',
            label: 'philosophy',
            posts: posts.filter(post => post.category === 'philosophy')
        },
        {
            category: 'technical',
            index: '02',
            label: 'technical',
            posts: posts.filter(post => post.category === 'technical')
        }
    ];

    return (
        <div className="home-page">
            <div className="noise-overlay" />

            <header className="header">
                <h1 className="visually-hidden">Caffeine Brain by Lalithnarayan Chandrashekar</h1>
                <pre
                    className="ascii-logo"
                    aria-hidden="true"
                >
                    {asciiArt}
                </pre>

                <SocialLinks />

                <a className="about-link" href="/about/">
                    03 / about
                </a>

                <div className="divider" />
            </header>

            <main className="ledgers">
                {ledgers.map(ledger => (
                    <section
                        key={ledger.category}
                        className={`ledger ledger--${ledger.category}`}
                        aria-labelledby={`${ledger.category}-heading`}
                    >
                        <div className="ledger-header">
                            <h2 id={`${ledger.category}-heading`} className="ledger-title">
                                <span className="ledger-index">{ledger.index} /</span>
                                {ledger.label}
                            </h2>
                            <span
                                className="ledger-count"
                                aria-label={`${ledger.posts.length} ${ledger.posts.length === 1 ? 'post' : 'posts'}`}
                            >
                                {String(ledger.posts.length).padStart(2, '0')}
                            </span>
                        </div>

                        <ul className="ledger-posts">
                            {ledger.posts.map((post, index) => (
                                <li
                                    key={post.id}
                                    className="post-entry"
                                >
                                    <a className="post-item" href={`/post/${post.id}/`}>
                                        <span className="post-date">{formatDate(post.date)}</span>
                                        <span className="post-title">{post.title}</span>
                                        {index === 0 && <span className="latest-badge">latest</span>}
                                    </a>
                                </li>
                            ))}
                        </ul>
                    </section>
                ))}
            </main>

            <footer className="footer">
                <div className="divider" />
                <span className="footer-text">where the map meets the territory</span>
            </footer>
        </div>
    );
};

export default HomePage;
