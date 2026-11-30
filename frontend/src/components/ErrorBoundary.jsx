import { Component } from 'react';

// Without a boundary, one error while drawing the page unmounts React and leaves a blank
// screen. Show what happened and a way back instead.
export default class ErrorBoundary extends Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    console.error('RagSale page error', error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return <main>
      <div className="panel" role="alert">
        <h2>Something went wrong</h2>
        <p>The page hit an error. Reload to continue; uploaded documents are not affected.</p>
        <p className="error-detail">{String(this.state.error.message || this.state.error)}</p>
        <button onClick={() => window.location.reload()}>Reload</button>
      </div>
    </main>;
  }
}
