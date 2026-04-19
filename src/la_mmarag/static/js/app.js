/**
 * LA-MMARAG Frontend Application
 * Handles file upload, chat interactions, and API communication
 */

// ==================== Configuration ====================
const CONFIG = {
  apiBaseUrl: window.location.origin,
  endpoints: {
    health: "/health",
    ingestDocument: "/ingest",
    query: "/query",
    documents: "/documents",
    config: "/config/settings",
  },
  settings: {
    confidenceThreshold: 0.7,
    topK: 5,
    showCitations: true,
    showConfidence: true,
  },
};

// ==================== State ====================
const state = {
  documents: [],
  messages: [],
  isLoading: false,
  sessionId: generateSessionId(),
};

// ==================== Utility Functions ====================
function generateSessionId() {
  return (
    "session_" + Math.random().toString(36).substr(2, 9) + "_" + Date.now()
  );
}

function formatFileSize(bytes) {
  if (bytes === 0) return "0 Bytes";
  const k = 1024;
  const sizes = ["Bytes", "KB", "MB", "GB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function formatInlineMarkdown(text) {
  return escapeHtml(text)
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.*?)\*/g, "<em>$1</em>")
    .replace(/`(.*?)`/g, "<code>$1</code>");
}

function isMarkdownTableDivider(line) {
  return /^\s*\|?\s*:?-{3,}:?(\s*\|\s*:?-{3,}:?)+\s*\|?\s*$/.test(line);
}

function parseMarkdownTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => formatInlineMarkdown(cell.trim()));
}

function renderMarkdownTables(text) {
  const lines = text.split("\n");
  const parts = [];
  let paragraphBuffer = [];

  const flushParagraph = () => {
    if (!paragraphBuffer.length) return;
    const paragraphText = paragraphBuffer.join("\n").trim();
    if (paragraphText) {
      parts.push(formatInlineMarkdown(paragraphText).replace(/\n/g, "<br>"));
    }
    paragraphBuffer = [];
  };

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const nextLine = lines[index + 1];
    const looksLikeTable =
      line.includes("|") && nextLine && isMarkdownTableDivider(nextLine);

    if (!looksLikeTable) {
      paragraphBuffer.push(line);
      continue;
    }

    flushParagraph();

    const headerCells = parseMarkdownTableRow(line);
    index += 2;
    const rowHtml = [];

    while (index < lines.length && lines[index].includes("|")) {
      const rowCells = parseMarkdownTableRow(lines[index]);
      rowHtml.push(`
        <tr>${rowCells.map((cell) => `<td>${cell}</td>`).join("")}</tr>
      `);
      index += 1;
    }

    index -= 1;
    parts.push(`
      <div class="message-table-wrap">
        <table class="message-table">
          <thead>
            <tr>${headerCells.map((cell) => `<th>${cell}</th>`).join("")}</tr>
          </thead>
          <tbody>
            ${rowHtml.join("")}
          </tbody>
        </table>
      </div>
    `);
  }

  flushParagraph();
  return parts.join("<br>");
}

function formatMarkdown(text) {
  return renderMarkdownTables(text);
}

// ==================== DOM Elements ====================
const elements = {
  // Upload
  uploadArea: document.getElementById("uploadArea"),
  fileInput: document.getElementById("fileInput"),
  uploadProgress: document.getElementById("uploadProgress"),
  progressFill: document.getElementById("progressFill"),
  progressText: document.getElementById("progressText"),

  // Documents
  documentsList: document.getElementById("documentsList"),

  // Chat
  chatMessages: document.getElementById("chatMessages"),
  chatInput: document.getElementById("chatInput"),
  sendBtn: document.getElementById("sendBtn"),
  clearChatBtn: document.getElementById("clearChatBtn"),

  // Status
  ollamaStatus: document.getElementById("ollamaStatus"),
  apiStatus: document.getElementById("apiStatus"),
  currentModel: document.getElementById("currentModel"),
  embedModel: document.getElementById("embedModel"),
  visionModel: document.getElementById("visionModel"),

  // Settings
  settingsBtn: document.getElementById("settingsBtn"),
  settingsModal: document.getElementById("settingsModal"),
  confidenceThreshold: document.getElementById("confidenceThreshold"),
  confidenceValue: document.getElementById("confidenceValue"),
  topK: document.getElementById("topK"),
  topKValue: document.getElementById("topKValue"),
  showCitations: document.getElementById("showCitations"),
  showConfidence: document.getElementById("showConfidence"),
  saveSettings: document.getElementById("saveSettings"),
};

// ==================== API Functions ====================
async function checkHealth() {
  try {
    const response = await fetch(
      `${CONFIG.apiBaseUrl}${CONFIG.endpoints.health}`,
    );
    const data = await response.json();

    elements.apiStatus.className = "status-indicator online";
    elements.ollamaStatus.className = data.ollama_connected
      ? "status-indicator online"
      : "status-indicator offline";

    // Update model info
    if (elements.currentModel) {
      elements.currentModel.textContent = data.current_model || "--";
    }
    if (elements.embedModel) {
      elements.embedModel.textContent = data.embedding_model || "--";
    }
    if (elements.visionModel) {
      elements.visionModel.textContent = data.vision_model || "--";
    }

    return data;
  } catch (error) {
    elements.apiStatus.className = "status-indicator offline";
    elements.ollamaStatus.className = "status-indicator offline";
    console.error("Health check failed:", error);
    return null;
  }
}

async function uploadFile(file) {
  const formData = new FormData();
  formData.append("file", file);

  try {
    showUploadProgress(true);
    updateProgress(0, "Starting upload...");

    const response = await fetch(
      `${CONFIG.apiBaseUrl}${CONFIG.endpoints.ingestDocument}`,
      {
        method: "POST",
        body: formData,
      },
    );

    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || "Upload failed");
    }

    updateProgress(100, "Processing document...");

    const result = await response.json();

    // Add to documents list
    const doc = {
      id: result.doc_id,
      name: file.name,
      size: file.size,
      pages: result.stats?.pages || 0,
      blocks: result.block_count || 0,
      sourceType: result.source_type || "document",
      uploadedAt: new Date(),
    };

    state.documents.push(doc);
    renderDocuments();

    // Show success message
    addSystemMessage(
      `✅ Successfully uploaded "${file.name}" (${doc.blocks} content blocks extracted)`,
    );

    setTimeout(() => showUploadProgress(false), 1000);

    return result;
  } catch (error) {
    console.error("Upload error:", error);
    updateProgress(0, `Error: ${error.message}`);
    addSystemMessage(`❌ Failed to upload "${file.name}": ${error.message}`);
    setTimeout(() => showUploadProgress(false), 3000);
    throw error;
  }
}

async function sendQuery(query) {
  try {
    const response = await fetch(
      `${CONFIG.apiBaseUrl}${CONFIG.endpoints.query}`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          query: query,
          session_id: state.sessionId,
          top_k: CONFIG.settings.topK,
          confidence_threshold: CONFIG.settings.confidenceThreshold,
        }),
      },
    );

    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || "Query failed");
    }

    return await response.json();
  } catch (error) {
    console.error("Query error:", error);
    throw error;
  }
}

// ==================== UI Functions ====================
function showUploadProgress(show) {
  elements.uploadProgress.style.display = show ? "block" : "none";
}

function updateProgress(percent, text) {
  elements.progressFill.style.width = `${percent}%`;
  elements.progressText.textContent = text;
}

function renderDocuments() {
  if (state.documents.length === 0) {
    elements.documentsList.innerHTML =
      '<p class="no-documents">No documents uploaded yet</p>';
    return;
  }

  elements.documentsList.innerHTML = state.documents
    .map(
      (doc) => `
        <div class="document-item" data-id="${doc.id}">
            <div class="document-icon">
                <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
                    <path d="M3 2a1 1 0 011-1h5.586a1 1 0 01.707.293l3.414 3.414a1 1 0 01.293.707V14a1 1 0 01-1 1H4a1 1 0 01-1-1V2z" fill="currentColor"/>
                </svg>
            </div>
            <div class="document-info">
                <div class="document-name" title="${escapeHtml(doc.name)}">${escapeHtml(doc.name)}</div>
                <div class="document-meta">${formatFileSize(doc.size)} • ${doc.blocks} blocks • ${escapeHtml(doc.sourceType)}</div>
            </div>
            <button class="document-remove" onclick="removeDocument('${doc.id}')" title="Remove">
                <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
                    <path d="M3 3l8 8M11 3L3 11" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
                </svg>
            </button>
        </div>
    `,
    )
    .join("");
}

function removeDocument(docId) {
  state.documents = state.documents.filter((d) => d.id !== docId);
  renderDocuments();
}

function addMessage(content, isUser = false, metadata = {}) {
  const messageHtml = createMessageHtml(content, isUser, metadata);

  // Remove typing indicator if exists
  const typingIndicator =
    elements.chatMessages.querySelector(".message.typing");
  if (typingIndicator) {
    typingIndicator.remove();
  }

  elements.chatMessages.insertAdjacentHTML("beforeend", messageHtml);
  scrollToBottom();
}

function addSystemMessage(content) {
  const html = `
        <div class="message assistant system">
            <div class="message-avatar">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                    <rect width="24" height="24" rx="6" fill="#64748b"/>
                    <path d="M12 8v4M12 16h.01" stroke="white" stroke-width="2" stroke-linecap="round"/>
                </svg>
            </div>
            <div class="message-content">
                <div class="message-bubble" style="background-color: var(--bg-tertiary);">
                    <p>${content}</p>
                </div>
            </div>
        </div>
    `;
  elements.chatMessages.insertAdjacentHTML("beforeend", html);
  scrollToBottom();
}

function createMessageHtml(content, isUser, metadata = {}) {
  const avatarHtml = isUser
    ? `<svg width="24" height="24" viewBox="0 0 24 24" fill="none">
               <circle cx="12" cy="8" r="4" fill="white"/>
               <path d="M4 20c0-4 4-7 8-7s8 3 8 7" fill="white"/>
           </svg>`
    : `<svg width="24" height="24" viewBox="0 0 24 24" fill="none">
               <rect width="24" height="24" rx="6" fill="#6366f1"/>
               <path d="M6 9h12M6 12h9M6 15h10" stroke="white" stroke-width="1.5" stroke-linecap="round"/>
           </svg>`;

  let citationsHtml = "";
  if (
    !isUser &&
    metadata.citations &&
    metadata.citations.length > 0 &&
    CONFIG.settings.showCitations
  ) {
    citationsHtml = `
            <div class="citations">
                <div class="citations-label">Sources</div>
                ${metadata.citations
                  .map(
                    (citation, i) => `
                    <div class="citation-item">
                        <span class="citation-number">${i + 1}</span>
                        <span class="citation-text">${escapeHtml(citation.source_document || "Document")}</span>
                        ${citation.modality ? `<span class="citation-modality">[${citation.modality}]</span>` : ""}
                    </div>
                `,
                  )
                  .join("")}
            </div>
        `;
  }

  let confidenceHtml = "";
  if (
    !isUser &&
    metadata.confidence !== undefined &&
    CONFIG.settings.showConfidence
  ) {
    const level =
      metadata.confidence >= 0.8
        ? "high"
        : metadata.confidence >= 0.5
          ? "medium"
          : "low";

    // Format response time
    let timeText = "";
    if (metadata.processing_time_ms !== undefined) {
      const timeMs = metadata.processing_time_ms;
      if (timeMs < 100) {
        timeText = `⚡ ${timeMs.toFixed(0)}ms`; // Cache hit or very fast
      } else if (timeMs < 1000) {
        timeText = `${timeMs.toFixed(0)}ms`;
      } else {
        timeText = `${(timeMs / 1000).toFixed(1)}s`;
      }
    }

    confidenceHtml = `
            <div class="confidence-badge ${level}">
                <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
                    <path d="M6 1v2M6 9v2M11 6h-2M3 6H1M9.5 2.5L8 4M4 8l-1.5 1.5M9.5 9.5L8 8M4 4L2.5 2.5" 
                          stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>
                </svg>
                Confidence: ${Math.round(metadata.confidence * 100)}%
                ${timeText ? ` • ${timeText}` : ""}
            </div>
        `;
  }

  return `
        <div class="message ${isUser ? "user" : "assistant"}">
            <div class="message-avatar">
                ${avatarHtml}
            </div>
            <div class="message-content">
                <div class="message-bubble">
                    ${formatMarkdown(content)}
                </div>
                ${citationsHtml}
                ${confidenceHtml}
            </div>
        </div>
    `;
}

function showTypingIndicator() {
  const html = `
        <div class="message assistant typing">
            <div class="message-avatar">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                    <rect width="24" height="24" rx="6" fill="#6366f1"/>
                    <path d="M6 9h12M6 12h9M6 15h10" stroke="white" stroke-width="1.5" stroke-linecap="round"/>
                </svg>
            </div>
            <div class="message-content">
                <div class="message-bubble typing-indicator">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                </div>
            </div>
        </div>
    `;
  elements.chatMessages.insertAdjacentHTML("beforeend", html);
  scrollToBottom();
}

function scrollToBottom() {
  elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
}

function clearChat() {
  // Keep only the welcome message
  const welcome = elements.chatMessages.querySelector(".message:first-child");
  elements.chatMessages.innerHTML = "";
  if (welcome) {
    elements.chatMessages.appendChild(welcome);
  }
  state.messages = [];
}

function updateSendButton() {
  const hasText = elements.chatInput.value.trim().length > 0;
  const hasDocuments = state.documents.length > 0;
  elements.sendBtn.disabled = !hasText || state.isLoading;
}

function autoResizeTextarea() {
  elements.chatInput.style.height = "auto";
  elements.chatInput.style.height =
    Math.min(elements.chatInput.scrollHeight, 120) + "px";
}

// ==================== Event Handlers ====================
async function handleSendMessage() {
  const query = elements.chatInput.value.trim();
  if (!query || state.isLoading) return;

  // Check if documents are uploaded
  if (state.documents.length === 0) {
    addSystemMessage(
      "⚠️ Please upload a document first before asking questions.",
    );
    return;
  }

  // Clear input
  elements.chatInput.value = "";
  autoResizeTextarea();
  updateSendButton();

  // Add user message
  addMessage(query, true);

  // Show typing indicator
  state.isLoading = true;
  showTypingIndicator();

  try {
    const response = await sendQuery(query);

    // Add assistant response
    addMessage(response.response, false, {
      citations: response.citations || [],
      confidence: response.confidence_score,
      processing_time_ms: response.processing_time_ms,
    });
  } catch (error) {
    // Remove typing indicator
    const typingIndicator =
      elements.chatMessages.querySelector(".message.typing");
    if (typingIndicator) typingIndicator.remove();

    addSystemMessage(`❌ Error: ${error.message}. Please try again.`);
  } finally {
    state.isLoading = false;
    updateSendButton();
  }
}

function handleFileUpload(files) {
  Array.from(files).forEach((file) => {
    const supportedExtensions = [
      ".pdf",
      ".txt",
      ".md",
      ".docx",
      ".png",
      ".jpg",
      ".jpeg",
      ".webp",
      ".bmp",
      ".tif",
      ".tiff",
    ];
    const lowerName = file.name.toLowerCase();

    if (
      supportedExtensions.some((extension) => lowerName.endsWith(extension))
    ) {
      uploadFile(file);
    } else {
      addSystemMessage(
        `⚠️ "${file.name}" is not supported. Upload PDF, TXT, DOCX, or image files.`,
      );
    }
  });
}

function openModal(modal) {
  modal.classList.add("open");
}

function closeModal(modal) {
  modal.classList.remove("open");
}

function loadSettings() {
  const saved = localStorage.getItem("lammarag_settings");
  if (saved) {
    CONFIG.settings = { ...CONFIG.settings, ...JSON.parse(saved) };
  }

  // Update UI
  elements.confidenceThreshold.value =
    CONFIG.settings.confidenceThreshold * 100;
  elements.confidenceValue.textContent =
    CONFIG.settings.confidenceThreshold.toFixed(2);
  elements.topK.value = CONFIG.settings.topK;
  elements.topKValue.textContent = CONFIG.settings.topK;
  elements.showCitations.checked = CONFIG.settings.showCitations;
  elements.showConfidence.checked = CONFIG.settings.showConfidence;
}

function saveSettingsToStorage() {
  CONFIG.settings.confidenceThreshold =
    elements.confidenceThreshold.value / 100;
  CONFIG.settings.topK = parseInt(elements.topK.value);
  CONFIG.settings.showCitations = elements.showCitations.checked;
  CONFIG.settings.showConfidence = elements.showConfidence.checked;

  localStorage.setItem("lammarag_settings", JSON.stringify(CONFIG.settings));
  closeModal(elements.settingsModal);
}

// ==================== Event Listeners ====================
function initEventListeners() {
  // Upload area click
  elements.uploadArea.addEventListener("click", () => {
    elements.fileInput.click();
  });

  // File input change
  elements.fileInput.addEventListener("change", (e) => {
    handleFileUpload(e.target.files);
    e.target.value = ""; // Reset for re-upload
  });

  // Drag and drop
  elements.uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    elements.uploadArea.classList.add("dragover");
  });

  elements.uploadArea.addEventListener("dragleave", () => {
    elements.uploadArea.classList.remove("dragover");
  });

  elements.uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    elements.uploadArea.classList.remove("dragover");
    handleFileUpload(e.dataTransfer.files);
  });

  // Chat input
  elements.chatInput.addEventListener("input", () => {
    updateSendButton();
    autoResizeTextarea();
  });

  elements.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  });

  // Send button
  elements.sendBtn.addEventListener("click", handleSendMessage);

  // Clear chat
  elements.clearChatBtn.addEventListener("click", clearChat);

  // Settings
  elements.settingsBtn.addEventListener("click", () => {
    openModal(elements.settingsModal);
  });

  // Close modals
  document.querySelectorAll(".close-modal, .modal-overlay").forEach((el) => {
    el.addEventListener("click", () => {
      closeModal(elements.settingsModal);
    });
  });

  // Settings sliders
  elements.confidenceThreshold.addEventListener("input", (e) => {
    elements.confidenceValue.textContent = (e.target.value / 100).toFixed(2);
  });

  elements.topK.addEventListener("input", (e) => {
    elements.topKValue.textContent = e.target.value;
  });

  // Save settings
  elements.saveSettings.addEventListener("click", saveSettingsToStorage);
}

// ==================== Initialization ====================
async function init() {
  console.log("LA-MMARAG Frontend initializing...");

  // Load settings
  loadSettings();

  // Init event listeners
  initEventListeners();

  // Check API health
  elements.apiStatus.className = "status-indicator checking";
  elements.ollamaStatus.className = "status-indicator checking";

  await checkHealth();

  // Periodic health check
  setInterval(checkHealth, 30000);

  console.log("LA-MMARAG Frontend initialized");
}

// Start the app
document.addEventListener("DOMContentLoaded", init);

// Export for global access
window.removeDocument = removeDocument;
