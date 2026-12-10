/**
 * CropCare AI — Leaf Health Checker Controller
 * Handles crop selection, leaf photo upload, simple validation,
 * sending the photo to the server, and showing plain-language results,
 * causes, and prevention tips.
 */

// API Configuration: use same origin when served by Flask/cloud host, or localhost:5000 for file:// and separate dev servers
const isLocalSeparateOrigin =
  window.location.protocol === 'file:' ||
  ['5500', '5501', '3000', '8000', '8080'].includes(window.location.port);
const API_BASE = isLocalSeparateOrigin ? 'http://localhost:5000' : '';
const API_CONFIG = {
  PREDICT_URL: `${API_BASE}/api/predict`,
  HEALTH_URL: `${API_BASE}/api/health`,
  TIMEOUT_MS: 45000
};

// Supported image types and max size
const VALID_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
const MAX_FILE_SIZE_BYTES = 12 * 1024 * 1024; // 12 MB

// State
let selectedCrop = null;
let selectedCropClasses = null;
let selectedFile = null;
let selectedFileUrl = null;

document.addEventListener('DOMContentLoaded', () => {
  initCropSelector();
  initDropZone();
  initSamplePicker();
  initAnalyzeButton();
  initResetButton();
  updateAnalyzeButtonState();
  checkBackendHealthSilently();
});

/**
 * 1. Crop Selection (14 Supported Crops)
 */
function initCropSelector() {
  const cropTiles = document.querySelectorAll('.crop-tile');

  cropTiles.forEach(tile => {
    tile.addEventListener('click', () => {
      selectCropTile(tile);
    });

    tile.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        selectCropTile(tile);
      }
    });
  });
}

function selectCropTile(tile) {
  const cropTiles = document.querySelectorAll('.crop-tile');
  const cropIndicator = document.getElementById('selectedCropIndicator');
  const cropName = tile.dataset.crop;
  const classCount = tile.dataset.classes;

  cropTiles.forEach(t => {
    t.classList.remove('selected');
    t.setAttribute('aria-checked', 'false');
  });

  tile.classList.add('selected');
  tile.setAttribute('aria-checked', 'true');

  selectedCrop = cropName;
  selectedCropClasses = classCount;

  if (cropIndicator) {
    cropIndicator.innerHTML = `
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="20 6 9 17 4 12"></polyline>
      </svg>
      <span>Picked: <strong>${escapeHtml(cropName)}</strong></span>
    `;
    cropIndicator.classList.remove('empty');
  }

  hideStatusMessage();
  hideResults();
  updateAnalyzeButtonState();
}

/**
 * 2. Drag-and-drop & File Picker Setup
 */
function initDropZone() {
  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('leafFileInput');
  const removeBtn = document.getElementById('removeImageBtn');

  if (!dropZone || !fileInput) return;

  dropZone.addEventListener('click', (e) => {
    if (e.target !== fileInput) {
      fileInput.click();
    }
  });

  ['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.remove('dragover');
    });
  });

  dropZone.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
      handleFileSelected(files[0]);
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
  });

  if (removeBtn) {
    removeBtn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      resetSelectedFile();
    });
  }
}

/**
 * Quick Example Leaf Loader (Selects Tomato and loads sample photo)
 */
function initSamplePicker() {
  const sampleBtn = document.getElementById('loadSampleBtn');
  if (!sampleBtn) return;

  sampleBtn.addEventListener('click', async () => {
    try {
      const tomatoTile = document.querySelector('.crop-tile[data-crop="Tomato"]');
      if (tomatoTile) {
        selectCropTile(tomatoTile);
      }

      const sampleUrl = 'assets/images/sample-leaf.jpg';
      const response = await fetch(sampleUrl);
      const blob = await response.blob();
      const file = new File([blob], 'sample_tomato_leaf.jpg', { type: 'image/jpeg' });
      handleFileSelected(file);
    } catch (err) {
      console.warn('Could not load sample leaf photo:', err);
      showClientFeedback('Could not load the example photo. Please choose your own photo instead.', 'warning');
    }
  });
}

/**
 * Handle Photo Selection & Simple Validation
 */
function handleFileSelected(file) {
  hideStatusMessage();
  hideResults();

  if (!VALID_TYPES.includes(file.type.toLowerCase())) {
    showClientFeedback('Please choose a JPG, PNG, or WEBP photo.', 'error');
    resetSelectedFile();
    return;
  }

  if (file.size > MAX_FILE_SIZE_BYTES) {
    const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
    showClientFeedback(`That photo is too large (${sizeMB} MB). Please pick a photo under 12 MB.`, 'error');
    resetSelectedFile();
    return;
  }

  selectedFile = file;

  if (selectedFileUrl) {
    URL.revokeObjectURL(selectedFileUrl);
  }
  selectedFileUrl = URL.createObjectURL(file);

  const previewCard = document.getElementById('previewCard');
  const previewImg = document.getElementById('previewImg');
  const filenameEl = document.getElementById('previewFilename');
  const filesizeEl = document.getElementById('previewFilesize');

  if (previewImg) previewImg.src = selectedFileUrl;
  if (filenameEl) filenameEl.textContent = file.name;
  if (filesizeEl) filesizeEl.textContent = formatBytes(file.size);

  if (previewCard) previewCard.classList.add('visible');
  updateAnalyzeButtonState();
}

/**
 * Reset Selected Photo
 */
function resetSelectedFile() {
  selectedFile = null;
  if (selectedFileUrl) {
    URL.revokeObjectURL(selectedFileUrl);
    selectedFileUrl = null;
  }

  const fileInput = document.getElementById('leafFileInput');
  if (fileInput) fileInput.value = '';

  const previewCard = document.getElementById('previewCard');
  if (previewCard) previewCard.classList.remove('visible');

  updateAnalyzeButtonState();
}

/**
 * 3. Enable Check Button Only After Both Crop & Photo Are Selected
 */
function updateAnalyzeButtonState() {
  const analyzeBtn = document.getElementById('analyzeBtn');
  const hintEl = document.getElementById('analyzePrereqHint');
  if (!analyzeBtn) return;

  const hasCrop = selectedCrop !== null;
  const hasFile = selectedFile !== null;

  if (hasCrop && hasFile) {
    analyzeBtn.disabled = false;
    analyzeBtn.removeAttribute('aria-disabled');
    if (hintEl) {
      hintEl.className = 'analyze-prereq-hint ready';
      hintEl.innerHTML = `
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="20 6 9 17 4 12"></polyline>
        </svg>
        <span>Ready to check your <strong>${escapeHtml(selectedCrop)}</strong> leaf</span>
      `;
    }
  } else {
    analyzeBtn.disabled = true;
    analyzeBtn.setAttribute('aria-disabled', 'true');
    if (hintEl) {
      hintEl.className = 'analyze-prereq-hint';
      if (!hasCrop && !hasFile) {
        hintEl.textContent = 'Pick a crop above and upload a leaf photo to start checking.';
      } else if (!hasCrop && hasFile) {
        hintEl.textContent = 'Photo loaded! Now pick your crop in Step 1.';
      } else if (hasCrop && !hasFile) {
        hintEl.textContent = `You picked ${selectedCrop}. Now upload a leaf photo in Step 2.`;
      }
    }
  }
}

/**
 * 4. Check Leaf Health Action
 */
function initAnalyzeButton() {
  const analyzeBtn = document.getElementById('analyzeBtn');
  if (!analyzeBtn) return;

  analyzeBtn.addEventListener('click', async () => {
    if (!selectedCrop || !selectedFile) {
      updateAnalyzeButtonState();
      return;
    }

    setLoadingState(true);
    hideStatusMessage();
    hideResults();

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);
      formData.append('crop', selectedCrop);

      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), API_CONFIG.TIMEOUT_MS);

      let response;
      try {
        response = await fetch(API_CONFIG.PREDICT_URL, {
          method: 'POST',
          body: formData,
          signal: controller.signal
        });
        clearTimeout(timeoutId);
      } catch (networkError) {
        clearTimeout(timeoutId);
        setLoadingState(false);
        showBackendOfflineMessage();
        return;
      }

      setLoadingState(false);

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        const message = errorData.error || 'Something went wrong while checking the photo.';
        showClientFeedback(message, 'error');
        return;
      }

      const result = await response.json();
      displayPredictionResults(result);

    } catch (err) {
      setLoadingState(false);
      console.error('Check request error:', err);
      showBackendOfflineMessage();
    }
  });
}

/**
 * Check Another Leaf Reset Action
 */
function initResetButton() {
  const resetBtn = document.getElementById('analyzeAnotherBtn');
  if (!resetBtn) return;

  resetBtn.addEventListener('click', () => {
    hideResults();
    resetSelectedFile();
    hideStatusMessage();

    const cropSection = document.getElementById('cropSelectorSection');
    if (cropSection) {
      cropSection.scrollIntoView({ behavior: 'smooth' });
    }
  });
}

/**
 * Toggle Button Loading State
 */
function setLoadingState(isLoading) {
  const analyzeBtn = document.getElementById('analyzeBtn');
  if (!analyzeBtn) return;

  if (isLoading) {
    analyzeBtn.disabled = true;
    analyzeBtn.dataset.originalHtml = analyzeBtn.innerHTML;
    analyzeBtn.innerHTML = `
      <span class="spinner" aria-hidden="true"></span>
      <span>Checking your ${escapeHtml(selectedCrop || 'crop')} leaf...</span>
    `;
  } else {
    analyzeBtn.disabled = !(selectedCrop && selectedFile);
    if (analyzeBtn.dataset.originalHtml) {
      analyzeBtn.innerHTML = analyzeBtn.dataset.originalHtml;
    }
  }
}

/**
 * Friendly Offline Notice when the Python server is not running
 */
function showBackendOfflineMessage() {
  const container = document.getElementById('statusFeedbackContainer');
  if (!container) return;

  const isLocalHost =
    window.location.protocol === 'file:' ||
    ['localhost', '127.0.0.1'].includes(window.location.hostname);

  const instructionsHtml = isLocalHost
    ? `
        <h4>Leaf Checker Is Not Running Yet</h4>
        <p>
          Your <strong>${escapeHtml(selectedCrop)}</strong> photo is ready, but the leaf-checking service on this computer is currently turned off.
        </p>
        <p style="margin-bottom: 0.5rem; font-weight: 600;">
          To turn it on, run this command in your project folder:
        </p>
        <div class="status-code-snippet">python app.py</div>
        <p style="font-size: 0.85rem; margin-top: 0.5rem; color: #6d4c1b;">
          Once it starts, click "Check Leaf Health" again to see your result.
        </p>
      `
    : `
        <h4>Leaf Checker Is Waking Up</h4>
        <p>
          The server did not respond in time (this can happen for a few seconds when the site first wakes up).
        </p>
        <p style="font-size: 0.85rem; margin-top: 0.5rem; color: #6d4c1b;">
          Please wait a moment and click "Check Leaf Health" again.
        </p>
      `;

  container.className = 'status-feedback-container visible';
  container.innerHTML = `
    <div class="status-card offline" role="alert">
      <div class="status-icon">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"></circle>
          <line x1="12" y1="8" x2="12" y2="12"></line>
          <line x1="12" y1="16" x2="12.01" y2="16"></line>
        </svg>
      </div>
      <div class="status-content">
        ${instructionsHtml}
      </div>
    </div>
  `;

  container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/**
 * Client Error/Warning Message
 */
function showClientFeedback(message, type = 'error') {
  const container = document.getElementById('statusFeedbackContainer');
  if (!container) return;

  const isError = type === 'error';
  container.className = 'status-feedback-container visible';
  container.innerHTML = `
    <div class="status-card ${isError ? 'error' : 'offline'}" role="alert">
      <div class="status-icon">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"></circle>
          <line x1="15" y1="9" x2="9" y2="15"></line>
          <line x1="9" y1="9" x2="15" y2="15"></line>
        </svg>
      </div>
      <div class="status-content">
        <h4>${isError ? 'Please Check Your Photo' : 'Notice'}</h4>
        <p>${escapeHtml(message)}</p>
      </div>
    </div>
  `;
}

function hideStatusMessage() {
  const container = document.getElementById('statusFeedbackContainer');
  if (container) {
    container.className = 'status-feedback-container';
    container.innerHTML = '';
  }
}

/**
 * Display Simple, User-Friendly Prediction Results
 */
function displayPredictionResults(data) {
  const resultsSection = document.getElementById('resultsSection');
  if (!resultsSection) return;

  const parsed = parseClassName(data.predicted_class || 'Unknown');
  const confidencePercent = formatConfidence(
    data.confidence !== undefined ? data.confidence : data.prediction_confidence
  );
  const isHealthy = parsed.isHealthy || (data.guidance && data.guidance.status === 'healthy');

  // Set image
  const resultImg = document.getElementById('resultImage');
  if (resultImg && selectedFileUrl) {
    resultImg.src = selectedFileUrl;
  }

  // Primary diagnosis banner elements
  const cropBadge = document.getElementById('resultCropBadge');
  const diagnosisName = document.getElementById('resultDiagnosisName');
  const confidenceVal = document.getElementById('resultConfidenceValue');
  const confidenceFill = document.getElementById('resultConfidenceFill');
  const consensusBadge = document.getElementById('resultConsensusBadge');

  if (cropBadge) {
    const displayCrop = data.crop || selectedCrop || parsed.crop;
    cropBadge.textContent = `Crop: ${displayCrop}`;
  }

  const friendlyTitle = (data.guidance && data.guidance.available && data.guidance.disease_name)
    ? data.guidance.disease_name
    : parsed.condition;

  if (diagnosisName) diagnosisName.textContent = friendlyTitle;
  if (confidenceVal) confidenceVal.textContent = `${confidencePercent}%`;
  if (confidenceFill) confidenceFill.style.width = `${confidencePercent}%`;

  if (consensusBadge) {
    consensusBadge.className = 'consensus-badge';
    if (isHealthy) {
      consensusBadge.classList.add('agreement');
      consensusBadge.textContent = 'Looks Healthy';
    } else {
      consensusBadge.textContent = 'Possible Problem Found';
    }
  }

  // Render simple uncertainty notice if low confidence or ambiguous
  renderUncertaintyNotice(data.uncertainty, friendlyTitle, data.crop || selectedCrop);

  // Leaf Affected Area (Simple Severity Summary)
  const severityBadge = document.getElementById('severityStatusBadge');
  const severityDesc = document.getElementById('severityAssessmentDesc');
  const folHealthyPct = document.getElementById('foliarHealthyPct');
  const folChlorosisPct = document.getElementById('foliarChlorosisPct');
  const folNecrosisPct = document.getElementById('foliarNecrosisPct');
  const folSegHealthy = document.getElementById('foliarSegHealthy');
  const folSegChlorosis = document.getElementById('foliarSegChlorosis');
  const folSegNecrosis = document.getElementById('foliarSegNecrosis');
  const sevTotalAffected = document.getElementById('sevTotalAffected');
  const sevSeverityLevel = document.getElementById('sevSeverityLevel');
  const sevLesionDensity = document.getElementById('sevLesionDensity');

  if (data.severity && data.severity.affected_percentage !== undefined) {
    const chlorosis = Number(data.severity.chlorosis_percentage || 0).toFixed(1);
    const necrosis = Number(data.severity.necrosis_percentage || 0).toFixed(1);
    const affectedNum = Number(data.severity.affected_percentage || 0);
    const affected = affectedNum.toFixed(1);
    const healthy = Math.max(0, 100 - Number(chlorosis) - Number(necrosis)).toFixed(1);

    const simpleLevel = simplifySeverityLevel(isHealthy, affectedNum);
    const spotCount = Number(data.severity.lesion_cluster_count || 0);

    if (severityBadge) severityBadge.textContent = simpleLevel;

    if (folHealthyPct) folHealthyPct.textContent = healthy;
    if (folChlorosisPct) folChlorosisPct.textContent = chlorosis;
    if (folNecrosisPct) folNecrosisPct.textContent = necrosis;

    if (folSegHealthy) folSegHealthy.style.width = `${healthy}%`;
    if (folSegChlorosis) folSegChlorosis.style.width = `${chlorosis}%`;
    if (folSegNecrosis) folSegNecrosis.style.width = `${necrosis}%`;

    if (sevTotalAffected) sevTotalAffected.textContent = `${affected}%`;
    if (sevSeverityLevel) sevSeverityLevel.textContent = simpleLevel;
    if (sevLesionDensity) {
      sevLesionDensity.textContent = (isHealthy || spotCount === 0) ? 'None' : `${spotCount} spots`;
    }

    if (severityDesc) {
      if (isHealthy || affectedNum < 2.5) {
        severityDesc.innerHTML = `Most of this leaf (<strong>${healthy}%</strong>) looks fresh and green with very little or no visible damage.`;
      } else {
        severityDesc.innerHTML = `About <strong>${affected}%</strong> of this leaf shows yellowing or brown spots, while <strong>${healthy}%</strong> still looks healthy green.`;
      }
    }
  } else {
    if (severityBadge) severityBadge.textContent = 'Leaf Check';
  }

  // Render Causes, Signs, and Prevention Tips
  renderDiseaseGuidance(data.guidance, data.predicted_class, data.crop || selectedCrop);

  // Render Other Possibilities (hide if there is only 1 option for this crop)
  const topBox = document.getElementById('topPredictionsBox');
  const topList = document.getElementById('topPredictionsList');
  const list = data.top_predictions || [];

  if (topBox && topList) {
    if (list.length > 1) {
      topBox.style.display = 'block';
      topList.innerHTML = list.slice(0, 4).map(item => {
        const itemParsed = parseClassName(item.class_name);
        const itemPct = formatConfidence(item.confidence);
        return `
          <li class="top-pred-item">
            <span class="top-pred-name" title="${escapeHtml(itemParsed.condition)}">${escapeHtml(itemParsed.condition)}</span>
            <div class="top-pred-bar">
              <div class="top-pred-bar-fill" style="width: ${itemPct}%"></div>
            </div>
            <span class="top-pred-val">${itemPct}%</span>
          </li>
        `;
      }).join('');
    } else {
      topBox.style.display = 'none';
      topList.innerHTML = '';
    }
  }

  resultsSection.classList.add('visible');
  resultsSection.scrollIntoView({ behavior: 'smooth' });
}

function simplifySeverityLevel(isHealthy, affectedPct) {
  if (isHealthy || affectedPct < 2.5) return 'Healthy';
  if (affectedPct < 10.0) return 'Mild';
  if (affectedPct < 25.0) return 'Moderate';
  if (affectedPct < 50.0) return 'High';
  return 'Very High';
}

function hideResults() {
  const resultsSection = document.getElementById('resultsSection');
  if (resultsSection) {
    resultsSection.classList.remove('visible');
  }
  const guidanceContainer = document.getElementById('diseaseGuidanceContainer');
  if (guidanceContainer) {
    guidanceContainer.style.display = 'none';
    guidanceContainer.innerHTML = '';
  }
  const alertContainer = document.getElementById('uncertaintyAlertContainer');
  if (alertContainer) {
    alertContainer.style.display = 'none';
    alertContainer.innerHTML = '';
  }
}

/**
 * Simple Uncertainty Notice when the photo is unclear or close between two issues
 */
function renderUncertaintyNotice(uncertainty, predictedDisease, cropName) {
  const container = document.getElementById('uncertaintyAlertContainer');
  if (!container) return;

  if (!uncertainty || !uncertainty.is_uncertain) {
    container.style.display = 'none';
    container.innerHTML = '';
    return;
  }

  const topPct = (uncertainty.top_confidence_percentage !== undefined)
    ? uncertainty.top_confidence_percentage
    : '0.0';

  container.style.display = 'block';
  container.innerHTML = `
    <div class="uncertainty-alert-card" role="alert">
      <div class="uncertainty-alert-header">
        <div class="uncertainty-alert-title-wrap">
          <div class="uncertainty-alert-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
              <line x1="12" y1="9" x2="12" y2="13"></line>
              <line x1="12" y1="17" x2="12.01" y2="17"></line>
            </svg>
          </div>
          <div>
            <div class="uncertainty-alert-title">Not 100% Sure About This Photo</div>
            <div class="uncertainty-alert-subtitle">
              Match certainty: <strong>${escapeHtml(String(topPct))}%</strong>
            </div>
          </div>
        </div>
        <span class="uncertainty-alert-badge">Take a Closer Look</span>
      </div>

      <div class="uncertainty-alert-body">
        <p class="uncertainty-alert-text">
          ${escapeHtml(uncertainty.advisory_reason || `The leaf marks could match ${predictedDisease} or a similar plant issue.`)}
        </p>
        <p class="uncertainty-alert-action" style="margin-bottom: 0;">
          Try taking another clear, close-up photo in natural daylight, check the underside of the leaf for spots or tiny bugs, or ask a local garden expert.
        </p>
      </div>
    </div>
  `;
}

/**
 * Render Simple Causes, Signs, Prevention & Care Guidance
 */
function renderDiseaseGuidance(guidance, predictedClass, cropName) {
  const container = document.getElementById('diseaseGuidanceContainer');
  if (!container) return;

  if (!guidance || !guidance.available) {
    container.style.display = 'flex';
    container.innerHTML = `
      <div class="guidance-header">
        <div class="guidance-title-wrap">
          <div class="guidance-title-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="10"></circle>
              <line x1="12" y1="8" x2="12" y2="12"></line>
              <line x1="12" y1="16" x2="12.01" y2="16"></line>
            </svg>
          </div>
          <div class="guidance-title-text">Care Tips Not Available</div>
        </div>
        <span class="guidance-status-pill unavailable">Info</span>
      </div>
      <p class="guidance-desc-text">
        We do not have simple care tips saved for this leaf result yet. Please ask a local garden center or farm advisor for advice.
      </p>
    `;
    return;
  }

  const isHealthy = guidance.status === 'healthy';
  const headerTitle = isHealthy
    ? `Keeping Your ${escapeHtml(guidance.crop || cropName)} Healthy`
    : 'Causes, Signs & How to Prevent It';
  const statusPill = isHealthy
    ? '<span class="guidance-status-pill healthy">Healthy Care</span>'
    : '<span class="guidance-status-pill diseased">Care Tips</span>';

  const causesArray = Array.isArray(guidance.causes)
    ? guidance.causes
    : (guidance.causes ? [guidance.causes] : []);

  const causesList = causesArray.map(item => `
    <li class="guidance-list-item">${escapeHtml(item)}</li>
  `).join('');

  const preventionList = (guidance.prevention || []).map(item => `
    <li class="guidance-list-item">${escapeHtml(item)}</li>
  `).join('');

  const managementList = (guidance.management || []).map(item => `
    <li class="guidance-list-item">${escapeHtml(item)}</li>
  `).join('');

  const sourceLinks = (guidance.source_urls || []).map(src => {
    const url = typeof src === 'string' ? src : src.url;
    const title = (typeof src === 'object' && src.title) ? src.title : (url || 'Plant Care Guide');
    return `
      <li>
        <a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer" class="guidance-source-link">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"></path>
            <polyline points="15 3 21 3 21 9"></polyline>
            <line x1="10" y1="14" x2="21" y2="3"></line>
          </svg>
          <span>${escapeHtml(title)}</span>
        </a>
      </li>
    `;
  }).join('');

  container.style.display = 'flex';
  container.innerHTML = `
    <!-- Guidance Header -->
    <div class="guidance-header">
      <div class="guidance-title-wrap">
        <div class="guidance-title-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
          </svg>
        </div>
        <div>
          <div class="guidance-title-text">${headerTitle}</div>
          <div style="font-size: 0.82rem; color: var(--color-text-muted);">
            <strong>${escapeHtml(guidance.crop || cropName)}</strong> &bull; ${escapeHtml(guidance.disease_name)}
          </div>
        </div>
      </div>
      ${statusPill}
    </div>

    <!-- Signs to Look For -->
    <div class="guidance-section">
      <div class="guidance-section-heading">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path>
          <circle cx="12" cy="12" r="3"></circle>
        </svg>
        <span>${isHealthy ? 'What a Healthy Leaf Looks Like' : 'Signs to Look For'}</span>
      </div>
      <p class="guidance-desc-text">${escapeHtml(guidance.symptoms)}</p>
    </div>

    <!-- Simple Causes -->
    ${causesList ? `
      <div class="guidance-section">
        <div class="guidance-section-heading">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="10"></circle>
            <line x1="12" y1="16" x2="12" y2="12"></line>
            <line x1="12" y1="8" x2="12.01" y2="8"></line>
          </svg>
          <span>${isHealthy ? 'What Keeps It Healthy' : 'What Causes This'}</span>
        </div>
        <ul class="guidance-list">
          ${causesList}
        </ul>
      </div>
    ` : ''}

    <!-- Simple Prevention Tips -->
    <div class="guidance-section">
      <div class="guidance-section-heading">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="9 11 12 14 22 4"></polyline>
          <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"></path>
        </svg>
        <span>${isHealthy ? 'Easy Habits to Prevent Problems' : 'How to Prevent It'}</span>
      </div>
      <ul class="guidance-list">
        ${preventionList}
      </ul>
    </div>

    <!-- Simple Everyday Care / What to Do -->
    <div class="guidance-section">
      <div class="guidance-section-heading">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"></path>
        </svg>
        <span>${isHealthy ? 'Everyday Care Tips' : 'What You Can Do Now'}</span>
      </div>
      <ul class="guidance-list">
        ${managementList}
      </ul>
    </div>

    <!-- When to Ask an Expert -->
    <div class="guidance-help-box">
      <div style="font-weight: 700; margin-bottom: 0.25rem; color: var(--color-primary-dark); display: flex; align-items: center; gap: 0.4rem;">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"></circle>
          <line x1="12" y1="16" x2="12" y2="12"></line>
          <line x1="12" y1="8" x2="12.01" y2="8"></line>
        </svg>
        <span>When to Ask a Local Expert</span>
      </div>
      <div>${escapeHtml(guidance.when_to_seek_help)}</div>
    </div>

    <!-- Simple Safety Tip -->
    <div class="guidance-safety-note">
      <strong>Safety Tip:</strong> Always read garden product labels carefully and check with a local garden center or farm advisor before using strong sprays.
    </div>

    <!-- Helpful Reading Links -->
    ${sourceLinks ? `
      <div class="guidance-sources-box">
        <div class="guidance-sources-title">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path>
            <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path>
          </svg>
          <span>Helpful Plant Care Guides</span>
        </div>
        <ul class="guidance-sources-list">
          ${sourceLinks}
        </ul>
      </div>
    ` : ''}
  `;
}

/**
 * Helper: Parse raw class label into clean everyday text
 */
function parseClassName(rawClass) {
  if (!rawClass) return { crop: 'Crop', condition: 'Unknown', fullTitle: 'Unknown', isHealthy: false };

  const parts = rawClass.split('___');
  let rawCrop = parts[0] || 'Unknown';
  let rawCond = parts[1] || 'healthy';

  const crop = rawCrop
    .replace(/_/g, ' ')
    .replace('Pepper, bell', 'Bell Pepper')
    .replace('Cherry (including sour)', 'Cherry')
    .replace('Corn (maize)', 'Corn');

  let isHealthy = rawCond.toLowerCase() === 'healthy';
  let condition = rawCond.replace(/_/g, ' ').trim();

  if (isHealthy) {
    condition = `Healthy ${crop} Leaf`;
  } else if (condition.toLowerCase().includes('haunglongbing')) {
    condition = 'Citrus Greening';
  } else if (condition.toLowerCase().includes('esca')) {
    condition = 'Grape Esca (Black Measles)';
  } else if (condition.toLowerCase().includes('spider mites')) {
    condition = 'Spider Mites';
  } else if (condition.toLowerCase().includes('cercospora')) {
    condition = 'Gray Leaf Spot';
  } else if (condition.toLowerCase().includes('isariopsis')) {
    condition = 'Grape Leaf Blight';
  }

  return {
    crop: crop,
    condition: condition,
    fullTitle: `${crop} — ${condition}`,
    isHealthy: isHealthy
  };
}

function formatConfidence(conf) {
  if (conf === undefined || conf === null) return '0.0';
  const val = Number(conf);
  if (isNaN(val)) return '0.0';
  const pct = val <= 1.0 ? val * 100 : val;
  return pct.toFixed(1);
}

function formatBytes(bytes) {
  if (bytes === 0) return '0 Bytes';
  const k = 1024;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

async function checkBackendHealthSilently() {
  try {
    const res = await fetch(API_CONFIG.HEALTH_URL, { method: 'GET', mode: 'cors' });
    if (res.ok) {
      const serverStatusBadge = document.getElementById('serverStatusBadge');
      if (serverStatusBadge) {
        serverStatusBadge.innerHTML = '<span class="badge-dot" style="width: 7px; height: 7px;"></span> Online &amp; Ready';
        serverStatusBadge.style.backgroundColor = 'var(--color-sage)';
        serverStatusBadge.style.color = 'var(--color-primary)';
      }
    }
  } catch (e) {
    // Expected when Flask server is not running
  }
}
