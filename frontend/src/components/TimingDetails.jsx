const secondsFormat = new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const distanceFormat = new Intl.NumberFormat(undefined, { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const seconds = value => `${secondsFormat.format(value)} s`;

// Technical details for whoever needs them: how long each step took and how close each
// source was to the question. Closed by default; sales users check the sources instead.
export default function TimingDetails({ timings, elapsedSeconds, sources = [] }) {
  if (!timings) return null;
  const distances = sources.filter(s => Number.isFinite(s.distance));
  return <details className="details">
    <summary>Details · {seconds(timings.total_seconds)}</summary>
    <table>
      <thead><tr><th>Step</th><th>Time</th><th>Calls</th></tr></thead>
      <tbody>
        {timings.stages.map(row => <tr key={row.name}>
          <td>{row.name}</td><td>{seconds(row.seconds)}</td><td>{row.calls}</td>
        </tr>)}
        <tr><td>Other backend work / waiting</td><td>{seconds(timings.other_seconds)}</td><td>—</td></tr>
      </tbody>
    </table>
    <p>Repeated steps are added together; nested steps are counted once. Times include waiting for the model.</p>
    {Number.isFinite(elapsedSeconds) && <p>Browser request time: {seconds(elapsedSeconds)}, including the network.</p>}
    {distances.length > 0 && <p>Search distance per source (lower is closer):{' '}
      {distances.map(s => `[${s.citation ?? '?'}] ${distanceFormat.format(s.distance)}`).join(', ')}</p>}
  </details>;
}
