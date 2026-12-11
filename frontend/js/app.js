let studyId = null;

const el = id => document.getElementById(id);

// Status indicator updater with visual state flags
const status = (message, state = 'default') => {
  const statusEl = el('status');
  const container = statusEl.closest('.status-box');
  if (statusEl) statusEl.textContent = message;
  
  if (container) {
    container.classList.remove('active', 'complete', 'error');
    if (state === 'active') container.classList.add('active');
    else if (state === 'complete') container.classList.add('complete');
    else if (state === 'error') container.classList.add('error');
  }
};

// File drag & drop + selection handling
const fileInput = el('file');
const dropZone = el('drop-zone');
const promptView = el('drop-zone-prompt');
const fileInfoCard = el('file-info-card');
const selectedFileName = el('selected-file-name');
const selectedFileSize = el('selected-file-size');
const btnChangeFile = el('btn-change-file');

function formatBytes(bytes, decimals = 2) {
  if (bytes === 0) return '0 Bytes';
  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

function handleFileSelection(file) {
  if (!file) return;
  selectedFileName.textContent = file.name;
  selectedFileSize.textContent = formatBytes(file.size);
  promptView.style.display = 'none';
  fileInfoCard.style.display = 'flex';
  el('analyze').disabled = true;
  status(`Scan loaded: "${file.name}". Click "Upload Scan" to prepare analysis.`, 'default');
}

if (fileInput) {
  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelection(e.target.files[0]);
    }
  });
}

if (dropZone) {
  ['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropZone.classList.add('dragover');
    }, false);
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
    }, false);
  });

  dropZone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files && files[0]) {
      fileInput.files = files;
      handleFileSelection(files[0]);
    }
  });
}

if (btnChangeFile) {
  btnChangeFile.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.value = '';
    fileInfoCard.style.display = 'none';
    promptView.style.display = 'flex';
    el('analyze').disabled = true;
    studyId = null;
    status('Select an MRI scan above to begin diagnostic pipeline.', 'default');
  });
}

// Upload scan handler
el('upload').onclick = async () => {
  const file = fileInput.files[0];
  if (!file) return status('Please select or drop an MRI file first.', 'error');

  const uploadBtn = el('upload');
  const originalText = uploadBtn.innerHTML;
  uploadBtn.disabled = true;
  uploadBtn.innerHTML = `<span>Ingesting...</span>`;

  const data = new FormData();
  data.append('file', file);
  status('Uploading scan & initializing DICOM pipeline…', 'active');

  try {
    const r = await fetch('/api/upload', { method: 'POST', body: data });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail);
    studyId = d.study_id;
    el('analyze').disabled = false;
    status('Upload complete. Ready for neural segmentation analysis.', 'complete');
  } catch (e) {
    status(`Upload failed: ${e.message}`, 'error');
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.innerHTML = originalText;
  }
};

// Analyze MRI handler
el('analyze').onclick = async () => {
  if (!studyId) return status('Please upload a scan first.', 'error');

  const analyzeBtn = el('analyze');
  const originalHtml = analyzeBtn.innerHTML;
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = `<span>Segmenting MRI...</span>`;

  status('Executing deep neural spatial segmentation & lesion boundary detection…', 'active');
  
  try {
    const r = await fetch(`/api/analysis/${studyId}`, { method: 'POST' });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail);
    show(d);
    el('scan-another').hidden = false;
    status(`Analysis completed successfully. Identified ${d.tumor_count} lesion region(s).`, 'complete');
  } catch (e) {
    status(`Analysis failed: ${e.message}`, 'error');
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.innerHTML = originalHtml;
  }
};

function show(d) {
  const resultsSec = el('results');
  resultsSec.hidden = false;
  resultsSec.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  el('count').textContent = d.tumor_count;
  el('model').textContent = `${d.model.name} ${d.model.version}${d.model.checkpoint ? ` ? ${d.model.checkpoint}` : ''}`;

  const xai = d.metadata?.xai || {};
  const images = xai.images || {};
  const methods = xai.methods || {};
  const visuals = xai.visualizations || {};
  el('xai-overall-status').textContent = `Explanation generation: ${xai.status || 'unavailable'}. Method statuses and reasons are listed below.`;
  setResultImage('xai-original', d.original_image_url, 'Original MRI image was not returned.', 'xai-original-note');
  setResultImage('annotated', d.annotated_image_url, 'Annotated MRI image was not returned.', 'annotated-note');
  setResultImage('xai-segmentation', d.segmentation_url || images.segmentation, 'Segmentation mask was not returned.', 'xai-segmentation-note');
  setResultImage('boundary-image', d.boundary_image_url || images.boundary, 'Boundary visualization was not returned.', 'boundary-image-note');

  for (const [method, visualKey] of [['gradcam', 'gradcam'], ['heatmap', 'input_gradient'], ['lime', 'lime'], ['shap', 'shap']]) {
    const noteId = `xai-${method}-note`;
    const detail = methods[method] || {};
    const visualization = visuals[visualKey] || {};
    setResultImage(`xai-${method}`, visualization.overlay_url || images[method],
      detail.note || visualization.reason || `${method} was not generated.`, noteId);
  }

  const methodLabels = { segmentation: 'Segmentation', gradcam: 'Grad-CAM', heatmap: 'Input Gradient', lime: 'LIME', shap: 'SHAP', counterfactual: 'Prediction Alternatives' };
  const statusList = el('xai-method-status');
  statusList.replaceChildren();
  for (const [key, label] of Object.entries(methodLabels)) {
    const method = methods[key] || { available: false, status: 'unavailable', note: 'No status was returned by the analysis API.' };
    const item = document.createElement('div');
    const title = document.createElement('strong');
    const state = method.status || (method.available ? 'success' : 'unavailable');
    item.className = `xai-method ${state === 'success' ? 'is-available' : state === 'error' ? 'is-error' : 'is-unavailable'}`;
    title.textContent = `${label} ? ${state.replaceAll('_', ' ')}`;
    const description = document.createElement('span');
    description.textContent = method.note || 'No technical reason was returned.';
    item.append(title, description);
    statusList.append(item);
  }
  el('xai-limitations').textContent = xai.limitations || 'No additional model limitations were returned.';
  el('xai-counterfactual-note').textContent = methods.counterfactual?.note || 'No prediction alternative was generated.';
  renderSegmentationExplanation(d, methods.segmentation || {});
  renderReliability(d, xai);
  renderConclusion(d.metadata?.conclusion || {});

  const bar = el('metric-bar-lesions');
  if (bar) bar.style.width = `${Math.min(100, Math.max(15, d.tumor_count * 30))}%`;
  el('warning').textContent = d.warnings && d.warnings.length ? d.warnings.join(' ') : '';

  const tumorRows = d.tumors.map(t => `
    <tr>
      <td><strong>${t.tumor_id}</strong></td>
      <td>${t.area_pixels.toLocaleString()}</td>
      <td>${t.width_pixels} ? ${t.height_pixels}</td>
      <td>${t.max_diameter_pixels.toFixed(1)} px</td>
      <td>(${t.centroid.map(v => v.toFixed(1)).join(', ')})</td>
    </tr>
  `).join('') || '<tr><td colspan="5" style="text-align:center;color:#64748b;">No retained foreground components were predicted. This does not rule out disease.</td></tr>';
  el('tumors').querySelector('tbody').innerHTML = tumorRows;

  const pairRows = d.pairwise_analysis.map(p => `
    <tr>
      <td><strong>${p.tumor_a} ? ${p.tumor_b}</strong></td>
      <td>${p.centroid_distance_pixels.toFixed(1)} px</td>
      <td>${p.boundary_distance_pixels.toFixed(1)} px</td>
      <td><span class="badge-pill">${p.relative_position}</span></td>
    </tr>
  `).join('') || '<tr><td colspan="4" style="text-align:center;color:#64748b;">Single component or no component; pairwise analysis is not applicable.</td></tr>';
  el('pairs').querySelector('tbody').innerHTML = pairRows;
}

function setResultImage(imageId, url, message, noteId = null) {
  const image = el(imageId);
  if (!image) return;
  const note = noteId ? el(noteId) : null;
  image.onerror = () => {
    image.hidden = true;
    if (note) {
      note.hidden = false;
      note.textContent = `Image could not be loaded from the analysis response: ${url}`;
    }
  };
  image.hidden = !url;
  image.removeAttribute('src');
  if (url) {
    if (note) note.hidden = true;
    image.src = url;
  } else if (note) {
    note.hidden = false;
    note.textContent = message;
  }
}

function renderSegmentationExplanation(result, method) {
  el('segmentation-explanation-note').textContent = method.note || 'No segmentation explanation was returned.';
  const container = el('segmentation-component-explanations');
  container.replaceChildren();
  for (const tumor of result.tumors || []) {
    const card = document.createElement('article');
    card.className = 'component-explanation';
    const title = document.createElement('strong');
    title.textContent = `${tumor.tumor_id} ? predicted component`;
    const details = document.createElement('p');
    const centroid = (tumor.centroid || []).map(value => Number(value).toFixed(1)).join(', ');
    details.textContent = `Area ${Number(tumor.area_pixels).toLocaleString()} px?; bounding dimensions ${tumor.width_pixels} ? ${tumor.height_pixels} px; maximum Feret diameter ${Number(tumor.max_diameter_pixels).toFixed(1)} px; centroid (row, column) (${centroid}).`;
    card.append(title, details);
    container.append(card);
  }
  if (!(result.tumors || []).length) {
    const message = document.createElement('p');
    message.className = 'component-explanation';
    message.textContent = 'No retained connected components were returned by segmentation.';
    container.append(message);
  }
}

function renderReliability(result, xai) {
  const list = el('model-reliability-details');
  list.replaceChildren();
  const model = result.model || {};
  const metrics = model.validation_metrics || {};
  const details = [
    `Active model: ${model.name || 'unknown'} v${model.version || 'unknown'} (${model.status || 'unknown'}).`,
    `Weights: ${model.checkpoint || 'not reported'}${model.checkpoint_epoch != null ? `, epoch ${model.checkpoint_epoch}` : ''}.`,
    model.parameter_count ? `Loaded parameter count: ${Number(model.parameter_count).toLocaleString()}.` : 'Loaded parameter count: not reported.',
    Object.keys(metrics).length ? `Checkpoint validation metrics: ${Object.entries(metrics).map(([key, value]) => `${key} ${Number(value).toFixed(3)}`).join(', ')}. These are not per-scan confidence.` : 'Checkpoint validation metrics were not returned.',
    xai.confidence == null ? 'Per-scan calibrated confidence and uncertainty are not available.' : `Reported confidence: ${xai.confidence}.`,
    ...(xai.limitations ? [xai.limitations] : []),
  ];
  for (const text of details) {
    const item = document.createElement('p');
    item.className = 'reliability-item';
    item.textContent = text;
    list.append(item);
  }
}

function renderConclusion(conclusion) {
  const container = el('conclusion-report-content');
  container.replaceChildren();
  const appendSection = (heading, content, asList = false) => {
    const title = document.createElement('h3');
    title.textContent = heading;
    container.append(title);
    if (asList) {
      const list = document.createElement('ul');
      for (const line of content || []) {
        const item = document.createElement('li');
        item.textContent = typeof line === 'string' ? line : `${line.method}: ${line.status}. ${line.note || ''}`;
        list.append(item);
      }
      container.append(list);
    } else {
      const paragraph = document.createElement('p');
      paragraph.textContent = content || 'No summary was returned.';
      if (heading === 'Final Conclusion') paragraph.className = 'conclusion-final';
      container.append(paragraph);
    }
  };
  appendSection('Analysis Summary', conclusion.analysis_summary);
  appendSection('Segmentation Findings', conclusion.segmentation_findings, true);
  appendSection('Measurement Method', conclusion.measurement_method);
  appendSection('Explainable AI Summary', conclusion.xai_summary, true);
  appendSection('Model Reliability and Limitations', conclusion.model_reliability, true);
  appendSection('Final Conclusion', conclusion.final_conclusion);
}

// Technical report exports
async function downloadAnalysisReport(format) {
  if (!studyId) return;
  status(`Generating ${format.toUpperCase()} analysis report?`, 'active');
  try {
    const r = await fetch(`/api/reports/${studyId}/${format}`, { method: 'POST' });
    const d = await r.json();
    if (!r.ok) return status(`Report failed: ${d.detail}`, 'error');
    window.open(d.download_url, '_blank');
    status(`${format.toUpperCase()} analysis report ready for download.`, 'complete');
  } catch (e) {
    status(`Report error: ${e.message}`, 'error');
  }
}
el('pdf').onclick = () => downloadAnalysisReport('pdf');
el('docx').onclick = () => downloadAnalysisReport('docx');

// Doctor's Report PDF
el('doctor-report').onclick = async () => {
  if (!studyId) return;
  status("Generating clinical Doctor's Comprehensive Report PDF…", 'active');
  try {
    const r = await fetch(`/api/doctor-report/${studyId}`, { method: 'POST' });
    const d = await r.json();
    if (!r.ok) return status(`Doctor's report failed: ${d.detail}`, 'error');
    window.open(d.download_url, '_blank');
    status(`Doctor's Comprehensive Report PDF opened.`, 'complete');
  } catch (e) {
    status(`Doctor's report error: ${e.message}`, 'error');
  }
};

// Scan Another — full UI reset
el('scan-another').onclick = () => {
  // Reset file input & dropzone
  fileInput.value = '';
  promptView.style.display = 'flex';
  fileInfoCard.style.display = 'none';

  // Reset buttons
  el('analyze').disabled = true;
  el('scan-another').hidden = true;

  // Hide results
  el('results').hidden = true;

  // Clear state
  studyId = null;

  // Reset status
  status('Select or drop an MRI image to begin.', 'default');

  // Scroll back to top
  window.scrollTo({ top: 0, behavior: 'smooth' });
};
