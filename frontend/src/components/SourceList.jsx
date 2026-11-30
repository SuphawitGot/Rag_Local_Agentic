// A source chip opens the original PDF in a new tab, at the cited page (#page=N works in
// Chrome, Edge and Firefox; Safari on iPad opens page 1).
function pdfLink(metadata) {
  if (!metadata?.document_id) return null;
  const page = Number.isInteger(metadata.page) ? `#page=${metadata.page}` : '';
  return `/api/documents/${encodeURIComponent(metadata.document_id)}/file${page}`;
}

const sourceName = (source, index) => source.metadata?.filename?.replace(/\.pdf$/i, '')
  ?? source.metadata?.source ?? `Source ${index + 1}`;

export default function SourceList({ sources = [] }) {
  if (!sources.length) return null;
  return <div className="sources">
    <p className="sources-title">Sources: open a page to check the answer</p>
    <ul className="source-chips">{sources.map((source, index) => {
      const name = sourceName(source, index);
      const link = pdfLink(source.metadata);
      const page = source.metadata?.page;
      const label = <>
        <span className="num">{source.citation ?? index + 1}</span>
        <span className="name" translate="no">{name}</span>
        {page != null && <span className="page">page&nbsp;{page}</span>}
      </>;
      return <li key={source.id ?? index} style={{ maxWidth: '100%' }}>
        {link
          ? <a className="source-chip" href={link} target="_blank" rel="noopener noreferrer"
              title={`${name}${page != null ? `, page ${page}` : ''} (opens the PDF in a new tab)`}>
              {label}<span className="sr-only"> (opens in a new tab)</span></a>
          : <span className="source-chip">{label}</span>}
      </li>;
    })}</ul>
    <details className="excerpts">
      <summary>Show the quoted text</summary>
      <ol>{sources.map((source, index) => <li key={source.id ?? index} value={source.citation ?? index + 1}>
        <strong translate="no">{sourceName(source, index)}</strong>
        {source.metadata?.page != null && <span>, page {source.metadata.page}</span>}
        <p>{source.text}</p>
      </li>)}</ol>
    </details>
  </div>;
}
