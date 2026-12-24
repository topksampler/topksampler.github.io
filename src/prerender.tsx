import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { renderToStaticMarkup } from 'react-dom/server';
import App from './App';
import { loadPosts, type Post } from './utils/contentLoader';

const origin = 'https://topksampler.github.io';
const author = 'Lalithnarayan Chandrashekar';
const site = 'Caffeine Brain';
const portrait = origin + '/images/about/lalithnarayan-chandrashekar.jpg';

interface Page {
  path: string;
  title: string;
  description: string;
  post?: Post;
}

function excerpt(markdown: string) {
  const text = markdown
    .replace(/```[\s\S]*?```/g, '')
    .replace(/^#{1,6} .*|^---$/gm, '')
    .replace(/!?\[([^\]]*)\]\([^)]+\)/g, '$1')
    .replace(/[`*_>]/g, '')
    .replace(/\s+/g, ' ').trim();
  if (text.length <= 160) return text;
  const sentences = text.slice(0, 160).match(/^.{80,}[.!?](?=\s|$)/);
  return sentences?.[0] ?? text.slice(0, 158).replace(/\s+\S*$/, '') + '…';
}

function pageHead({ path, title, description, post }: Page) {
  const url = origin + path;
  const schema = {
    '@context': 'https://schema.org',
    '@type': post ? 'BlogPosting' : path === '/' ? 'Blog' : 'AboutPage',
    url, name: title, description,
    author: { '@type': 'Person', name: author, url: origin + '/about/' },
    ...(post && { headline: post.title, datePublished: post.date, articleSection: post.category }),
  };
  return <>
    <title>{title}</title>
    <meta name="description" content={description} />
    <meta name="author" content={author} />
    <link rel="canonical" href={url} />
    <meta property="og:site_name" content={site} />
    <meta property="og:type" content={post ? 'article' : 'website'} />
    <meta property="og:url" content={url} />
    <meta property="og:title" content={title} />
    <meta property="og:description" content={description} />
    <meta property="og:image" content={portrait} />
    <meta property="og:image:alt" content={author} />
    {post && <meta property="article:published_time" content={post.date} />}
    <meta name="twitter:card" content="summary" />
    <meta name="twitter:creator" content="@topksampler" />
    <script type="application/ld+json" dangerouslySetInnerHTML={{
      __html: JSON.stringify(schema).replace(/</g, '\\u003c'),
    }} />
  </>;
}

const pages: Page[] = [
  {
    path: '/', title: `${site} | ${author}`,
    description: `Essays by ${author} on ML systems, LLM inference, philosophy and inner life.`,
  },
  {
    path: '/about/', title: `About ${author} | ${site}`,
    description: `${author} works on LLM inference at AMD and writes about machine learning, software and philosophy.`,
  },
];

for (const post of loadPosts()) {
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(post.id)) throw Error(`Invalid post ID: ${post.id}`);
  pages.push({
    path: `/post/${post.id}/`, title: `${post.title} | ${site}`,
    description: excerpt(post.content), post,
  });
}

const template = await readFile('dist/index.html', 'utf8');
const paths = new Set<string>();
for (const page of pages) {
  if (paths.has(page.path)) throw Error(`Duplicate page: ${page.path}`);
  paths.add(page.path);
  const html = template
    .replace('<!--page-head-->', () => renderToStaticMarkup(pageHead(page)))
    .replace('<!--page-content-->', () => renderToStaticMarkup(<div className="app"><App path={page.path} /></div>));
  if (!html.includes('<h1') || !html.includes(`rel="canonical" href="${origin}${page.path}"`)) {
    throw Error(`Missing heading or canonical URL on ${page.path}`);
  }
  if (page.path === '/') {
    for (const target of pages.slice(1)) {
      if (!html.includes(`href="${target.path}"`)) throw Error(`Missing homepage link to ${target.path}. Check the post category.`);
    }
  }
  if (page.post && (!page.post.content.trim() || !html.includes('<article'))) {
    throw Error(`Missing article content on ${page.path}`);
  }
  const dir = join('dist', page.path);
  await mkdir(dir, { recursive: true });
  await writeFile(join(dir, 'index.html'), html);
}
const urls = pages.map(({ path }) => `  <url><loc>${origin}${path}</loc></url>`);
await writeFile('dist/sitemap.xml', `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls.join('\n')}
</urlset>
`);
await writeFile('dist/robots.txt', `User-agent: *\nAllow: /\n\nSitemap: ${origin}/sitemap.xml\n`);
console.log(`Generated ${pages.length} static pages and sitemap.`);
