import React, { useMemo } from 'react';
import ReactMarkdown from 'react-markdown';
import SyntaxHighlighter from 'react-syntax-highlighter/dist/esm/prism';
import { atomDark } from 'react-syntax-highlighter/dist/esm/styles/prism';
import remarkGfm from 'remark-gfm';
import type { Post, SideNote } from '../utils/contentLoader';

interface ReadingPageProps {
    post: Post;
    prevPost?: { id: string; title: string } | null;
    nextPost?: { id: string; title: string } | null;
}

type MarkdownCodeProps = React.HTMLAttributes<HTMLElement> & {
    inline?: boolean;
    className?: string;
    children?: React.ReactNode;
};

type MarkdownBlockquoteProps = React.BlockquoteHTMLAttributes<HTMLQuoteElement> & {
    children?: React.ReactNode;
};

type MarkdownImgProps = React.ImgHTMLAttributes<HTMLImageElement>;

const normalizeNoteMatchText = (value: string) =>
    value
        .toLowerCase()
        .replace(/[`*_~>#()[\]{}|]/g, '')
        .replace(/\s+/g, ' ')
        .trim();

// Split content into sections and match notes to sections
const useSectionsWithNotes = (content: string, sideNotes?: SideNote[]) => {
    return useMemo(() => {
        // Split content by ## headings
        const sections = content.split(/(?=^## )/gm).filter(s => s.trim());

        return sections.map((section, index) => {
            const normalizedSection = normalizeNoteMatchText(section);

            // Find notes that belong to this section (anchor text appears in section)
            const matchingNotes = sideNotes?.filter(note =>
                normalizedSection.includes(normalizeNoteMatchText(note.anchor))
            ) || [];

            return {
                id: index,
                content: section,
                notes: matchingNotes
            };
        });
    }, [content, sideNotes]);
};

const ReadingPage: React.FC<ReadingPageProps> = ({
    post,
    prevPost,
    nextPost
}) => {
    const formatDate = (dateString: string) => {
        return new Date(dateString).toLocaleDateString('en-US', {
            timeZone: 'UTC',
            month: 'long',
            day: 'numeric',
            year: 'numeric'
        });
    };

    // Same ASCII logo as homepage
    const miniLogo = `   ██████╗ █████╗ ███████╗███████╗███████╗██╗███╗   ██╗███████╗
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

    const sectionsWithNotes = useSectionsWithNotes(post.content, post.sideNotes);

    const markdownComponents = {
        code({ inline, className, children }: MarkdownCodeProps) {
            const match = /language-(\w+)/.exec(className || '');
            return !inline && match ? (
                <div className="code-block">
                    <div className="code-header">
                        <span className="code-lang">{match[1]}</span>
                    </div>
                    <SyntaxHighlighter
                        style={atomDark}
                        language={match[1]}
                        PreTag="div"
                    >
                        {String(children).replace(/\n$/, '')}
                    </SyntaxHighlighter>
                </div>
            ) : (
                <code className={className}>
                    {children}
                </code>
            );
        },
        blockquote({ children }: MarkdownBlockquoteProps) {
            return (
                <blockquote className="styled-quote">
                    {children}
                </blockquote>
            );
        },
        img({ src, alt }: MarkdownImgProps) {
            return (
                <span className="post-figure">
                    <img className="post-figure-img" src={src} alt={alt || ''} />
                    {alt ? <span className="post-figure-caption">{alt}</span> : null}
                </span>
            );
        }
    };

    return (
        <div className="reading-page">
            <div className="noise-overlay" />

            <header className="reading-header">
                <a href="/" className="back-btn">
                    ← back
                </a>
                <a href="/" className="mini-logo" aria-label="Caffeine Brain">{miniLogo}</a>
                <span className="reading-date">{formatDate(post.date)}</span>
            </header>

            <div className="reading-layout">
                <article className="reading-content">
                    <div className="title-divider" />
                    <h1 className="reading-title">{post.title}</h1>
                    <div className="title-divider" />

                    <div className="markdown-body">
                        {sectionsWithNotes.map(section => (
                            <section key={section.id} className="content-section">
                                <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
                                    {section.content}
                                </ReactMarkdown>
                                {(['left', 'right'] as const).map(side => {
                                    const notes = section.notes.filter(note => (note.side || 'right') === side);
                                    return notes.length > 0 && (
                                        <aside key={side} className={`side-notes-absolute ${side}`}>
                                            {notes.map(note => (
                                                <div key={note.id} className="side-note">
                                                    <p>{note.note}</p>
                                                </div>
                                            ))}
                                        </aside>
                                    );
                                })}
                            </section>
                        ))}
                    </div>
                </article>
            </div>

            <footer className="reading-footer">
                <div className="nav-divider" />
                <nav className="post-navigation">
                    {prevPost ? (
                        <a className="nav-btn prev" href={`/post/${prevPost.id}/`}>
                            <span className="nav-arrow">←</span>
                            <span className="nav-title">{prevPost.title}</span>
                        </a>
                    ) : <div />}

                    {nextPost ? (
                        <a className="nav-btn next" href={`/post/${nextPost.id}/`}>
                            <span className="nav-title">{nextPost.title}</span>
                            <span className="nav-arrow">→</span>
                        </a>
                    ) : <div />}
                </nav>
            </footer>
        </div>
    );
};

export default ReadingPage;
