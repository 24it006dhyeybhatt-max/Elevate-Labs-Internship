
const video = document.getElementById("camera");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

const placeholder = document.getElementById("cameraPlaceholder");
const startBtn = document.getElementById("startCamera");
const stopBtn = document.getElementById("stopCamera");
const cameraNote = document.getElementById("cameraNote");

const predictionEl = document.getElementById("prediction");
const confidenceEl = document.getElementById("confidence");
const confidenceBar = document.getElementById("confidenceBar");
const movementEl = document.getElementById("movementStatus");

const sentenceBox = document.getElementById("sentence");
const sentenceStatus = document.getElementById("sentenceStatus");
const letterCount = document.getElementById("letterCount");

const acceptBtn = document.getElementById("acceptLetter");
const startSentenceBtn = document.getElementById("startSentence");

let stream = null;
let running = false;
let busy = false;
let sentenceActive = false;

let latestPrediction = "No Hand";
let lastAcceptedAt = 0;
let cameraTimer = null;

const connections = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17]
];

// ==============================
// SENTENCE FUNCTIONS
// ==============================

function updateCount() {
  letterCount.textContent = `${sentenceBox.value.length} chars`;
}

sentenceBox.addEventListener("input", updateCount);

function updateAcceptButton() {
  const validLetter = /^[A-Z]$/.test(latestPrediction);

  acceptBtn.disabled = !(sentenceActive && validLetter);
}

function toggleSentence() {
  sentenceActive = !sentenceActive;

  startSentenceBtn.textContent = sentenceActive
    ? "Finish sentence"
    : "Start sentence";

  startSentenceBtn.classList.toggle("btn-primary", !sentenceActive);
  startSentenceBtn.classList.toggle("btn-quiet", sentenceActive);

  sentenceStatus.textContent = sentenceActive
    ? "Sentence mode is active. Show a sign and press Enter to add it."
    : "Sentence mode finished. You can still edit or speak your message.";

  updateAcceptButton();
}

function acceptLetter() {
  if (!sentenceActive) {
    sentenceStatus.textContent = "Click Start sentence first.";
    return;
  }

  if (!/^[A-Z]$/.test(latestPrediction)) {
    sentenceStatus.textContent = "No clear alphabet prediction to accept.";
    return;
  }

  const now = Date.now();

  if (now - lastAcceptedAt < 250) {
    return;
  }

  sentenceBox.value += latestPrediction;

  lastAcceptedAt = now;

  updateCount();

  sentenceStatus.textContent =
    `Added ${latestPrediction} to your sentence.`;

  updateAcceptButton();
}

function addSpace() {
  if (!sentenceActive) {
    sentenceStatus.textContent =
      "Start sentence mode before adding a space.";
    return;
  }

  if (sentenceBox.value && !sentenceBox.value.endsWith(" ")) {
    sentenceBox.value += " ";
    updateCount();

    sentenceStatus.textContent = "Word space added.";
  }
}

function deleteLast() {
  sentenceBox.value = sentenceBox.value.slice(0, -1);
  updateCount();
}

function clearSentence() {
  if (confirm("Clear the complete sentence?")) {
    sentenceBox.value = "";

    updateCount();

    sentenceStatus.textContent = "Sentence cleared.";
  }
}

function speakSentence() {
  const text = sentenceBox.value.trim();

  if (!text) {
    sentenceStatus.textContent =
      "Please form a sentence before speaking.";
    return;
  }

  if (!("speechSynthesis" in window)) {
    sentenceStatus.textContent =
      "Speech synthesis is not supported in this browser.";
    return;
  }

  window.speechSynthesis.cancel();

  const utterance = new SpeechSynthesisUtterance(text);

  utterance.rate = 0.9;

  utterance.onstart = () => {
    sentenceStatus.textContent = "Speaking your sentence…";
  };

  utterance.onend = () => {
    sentenceStatus.textContent = "Speech completed.";
  };

  utterance.onerror = () => {
    sentenceStatus.textContent = "Speech could not be played.";
  };

  window.speechSynthesis.speak(utterance);
}

// ==============================
// CAMERA FUNCTIONS
// ==============================

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 960 },
        height: { ideal: 720 },
        facingMode: "user"
      },
      audio: false
    });

    video.srcObject = stream;

    await video.play();

    running = true;

    placeholder.style.display = "none";

    startBtn.disabled = true;
    stopBtn.disabled = false;

    cameraNote.textContent = "Camera connected";

    document.getElementById("systemStatus").textContent =
      "CAMERA CONNECTED";

    await fetch("/api/reset", {
      method: "POST"
    });

    cameraTimer = setInterval(sendFrame, 130);

  } catch (error) {
    cameraNote.textContent =
      error.name === "NotAllowedError"
        ? "Camera permission denied"
        : error.message;

    sentenceStatus.textContent =
      "Allow camera access in your browser, then try again.";
  }
}

function stopCamera() {
  running = false;

  if (cameraTimer) {
    clearInterval(cameraTimer);
    cameraTimer = null;
  }

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }

  stream = null;
  video.srcObject = null;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  placeholder.style.display = "flex";

  startBtn.disabled = false;
  stopBtn.disabled = true;

  cameraNote.textContent = "Camera is off";

  document.getElementById("systemStatus").textContent =
    "SYSTEM READY";

  predictionEl.textContent = "—";
  confidenceEl.textContent = "0%";
  confidenceBar.style.width = "0%";

  movementEl.textContent = "Waiting for hand movement…";

  latestPrediction = "No Hand";

  updateAcceptButton();

  fetch("/api/reset", {
    method: "POST"
  }).catch(() => {});
}

// ==============================
// SEND CAMERA FRAMES
// ==============================

async function sendFrame() {
  if (!running || busy || video.readyState < 2) {
    return;
  }

  busy = true;

  try {
    const temp = document.createElement("canvas");

    const width = 640;
    const height = 480;

    temp.width = width;
    temp.height = height;

    temp.getContext("2d").drawImage(
      video,
      0,
      0,
      width,
      height
    );

    const image = temp.toDataURL("image/jpeg", 0.78);

    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ image })
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Prediction request failed");
    }

    renderPrediction(data);

  } catch (error) {
    sentenceStatus.textContent =
      `Recognition error: ${error.message}`;

  } finally {
    busy = false;
  }
}

// ==============================
// DISPLAY PREDICTION
// ==============================

function renderPrediction(data) {
  latestPrediction = data.prediction || "Uncertain";

  predictionEl.textContent = latestPrediction;

  const pct = Math.max(
    0,
    Math.min(100, (data.confidence || 0) * 100)
  );

  confidenceEl.textContent = `${pct.toFixed(1)}%`;
  confidenceBar.style.width = `${pct}%`;

  movementEl.textContent = data.movement || "—";

  const [frameW, frameH] = data.frame_size || [640, 480];

  const w = video.videoWidth || frameW;
  const h = video.videoHeight || frameH;

  canvas.width = w;
  canvas.height = h;

  ctx.clearRect(0, 0, w, h);

  if (data.landmarks && data.landmarks.length === 21) {
    ctx.strokeStyle = "#35d5e8";
    ctx.lineWidth = Math.max(2, w / 400);

    connections.forEach(([a, b]) => {
      const p1 = data.landmarks[a];
      const p2 = data.landmarks[b];

      ctx.beginPath();

      ctx.moveTo(
        p1[0] * w / frameW,
        p1[1] * h / frameH
      );

      ctx.lineTo(
        p2[0] * w / frameW,
        p2[1] * h / frameH
      );

      ctx.stroke();
    });

    ctx.fillStyle = "#53dfa0";

    data.landmarks.forEach(([x, y]) => {
      ctx.beginPath();

      ctx.arc(
        x * w / frameW,
        y * h / frameH,
        Math.max(3, w / 240),
        0,
        Math.PI * 2
      );

      ctx.fill();
    });
  }

  updateAcceptButton();
}

// ==============================
// BUTTON EVENTS
// ==============================

startBtn.addEventListener("click", startCamera);

stopBtn.addEventListener("click", stopCamera);

startSentenceBtn.addEventListener("click", toggleSentence);

acceptBtn.addEventListener("click", acceptLetter);

document.getElementById("addSpace")
  .addEventListener("click", addSpace);

document.getElementById("deleteChar")
  .addEventListener("click", deleteLast);

document.getElementById("clearSentence")
  .addEventListener("click", clearSentence);

document.getElementById("speakSentence")
  .addEventListener("click", speakSentence);

// ==============================
// KEYBOARD SHORTCUTS
// ==============================

document.addEventListener("keydown", event => {

  const tag = event.target.tagName;

  const typing =
    tag === "TEXTAREA" || tag === "INPUT";

  // ENTER ALWAYS ACCEPTS THE PREDICTED LETTER
  if (event.key === "Enter") {
    event.preventDefault();
    acceptLetter();
    return;
  }

  // Do not interfere with normal typing for other keys
  if (typing && event.key !== "Escape") {
    return;
  }

  if (event.key === " ") {
    event.preventDefault();
    addSpace();
  }

  else if (event.key === "Backspace") {
    event.preventDefault();
    deleteLast();
  }

  else if (event.key.toLowerCase() === "c") {
    clearSentence();
  }

  else if (event.key.toLowerCase() === "s") {
    speakSentence();
  }

  else if (event.key.toLowerCase() === "q") {
    stopCamera();
  }

  else if (event.key.toLowerCase() === "e") {
    sentenceBox.focus();
  }

});

window.addEventListener("beforeunload", stopCamera);

// INITIAL SETUP

updateCount();
updateAcceptButton();
