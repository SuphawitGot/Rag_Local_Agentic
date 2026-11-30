export function reportBlob(report) {
  return new Blob([report.markdown], { type: 'text/markdown;charset=utf-8' });
}

export function downloadReport(report) {
  // The report already contains its source list, so the file is readable on its own.
  const url = URL.createObjectURL(reportBlob(report));
  const link = document.createElement('a');
  link.href = url;
  link.download = report.filename || 'project-report.md';
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
