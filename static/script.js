// Advice messages for each predicted class
const advice = {
  "Acne": [
    "Keep your skin clean by washing gently twice a day",
    "Avoid touching your face",
    "Drink plenty of water and eat a balanced diet",
    "Reduce stress levels",
    "Do not pop or squeeze pimples as this can cause scarring"
  ],

  "Hairloss": [
    "Maintain a healthy diet rich in vitamins and minerals",
    "Reduce stress and get enough sleep",
    "Avoid tight hairstyles and be gentle when brushing",
    "Stay hydrated and keep a healthy lifestyle"
  ],

  "Nail Fungus": [
    "Keep your nails clean, short, and dry at all times",
    "Avoid sharing personal nail tools",
    "Wear breathable footwear and change socks regularly",
    "Keep affected areas as dry as possible"
  ],

  "Skin Allergy": [
    "Identify and avoid triggers such as soaps, fabrics, or foods",
    "Keep your skin moisturized with fragrance-free products",
    "Avoid scratching the affected area",
    "Wear loose, soft clothing"
  ],

  "Normal": [
    "Stay hydrated and eat a balanced diet",
    "Use sunscreen daily",
    "Cleanse gently and moisturize regularly",
    "Get enough sleep to maintain healthy skin"
  ]
};

// Main page elements
const uploadBox = document.getElementById("uploadBox");
const fileInput = document.getElementById("fileInput");
const previewImg = document.getElementById("previewImg");
const uploadPlaceholder = document.getElementById("uploadPlaceholder");
const predictBtn = document.getElementById("predictBtn");

// Open file picker when the upload box is clicked
uploadBox.addEventListener("click", () => {
  fileInput.click();
});

// Show image preview after selecting a file
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];

  if (!file) {
    return;
  }

  const reader = new FileReader();

  reader.onload = (event) => {
    previewImg.src = event.target.result;
    previewImg.style.display = "block";
    uploadPlaceholder.style.display = "none";
    predictBtn.disabled = false;
  };

  reader.readAsDataURL(file);
});

// Send the selected image to Flask for prediction
predictBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];

  if (!file) {
    return;
  }

  showLoadingPage();

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData
    });

    const data = await response.json();

    // If Flask rejects the image, show the error and return to upload page
    if (!response.ok) {
      alert("⚠️ " + (data.error || "Low confidence in diagnosis. Please try a clearer photo."));
      showUploadPage();
      return;
    }

    // Display prediction result
    document.getElementById("resultImg").src = data.image_url;
    document.getElementById("resultDisease").textContent = data.disease;
    document.getElementById("resultConfidence").textContent = data.confidence + "%";

    updateAdvice(data.disease);
    updatePredictionBars(data.all_predictions, data.disease);

    showResultPage();

  } catch (err) {
    console.error("Fetch Error:", err);
    alert("An error occurred while connecting to the server. Please check if the Flask server is running.");
    showUploadPage();
  }
});

// Update advice list based on the predicted disease
function updateAdvice(disease) {
  const points = advice[disease] || [];
  const adviceText = document.getElementById("adviceText");

  adviceText.innerHTML = points.map((point) => `<li>${point}</li>`).join("");
}

// Update prediction percentage bars
function updatePredictionBars(allPredictions, topDisease) {
  const barsContainer = document.getElementById("allBars");
  barsContainer.innerHTML = "";

  const sortedPredictions = Object.entries(allPredictions).sort((a, b) => b[1] - a[1]);

  for (const [name, confidence] of sortedPredictions) {
    const isTop = name === topDisease;

    barsContainer.innerHTML += `
      <div class="bar-row ${isTop ? "top-bar" : ""}">
        <span class="bar-name">${name}</span>
        <div class="bar-track">
          <div class="bar-fill" style="width:${confidence}%"></div>
        </div>
        <span class="bar-pct">${confidence}%</span>
      </div>`;
  }
}

// Reset the upload form and allow the user to try another image
function tryAgain() {
  fileInput.value = "";
  previewImg.style.display = "none";
  previewImg.src = "";
  uploadPlaceholder.style.display = "flex";
  predictBtn.disabled = true;

  document.getElementById("resultPage").style.display = "none";
  document.getElementById("uploadPage").style.display = "block";
}

// Show the advice page
function showAdvice() {
  document.getElementById("resultPage").style.display = "none";
  document.getElementById("advicePage").style.display = "block";
}

// Return from advice page to result page
function backToResult() {
  document.getElementById("advicePage").style.display = "none";
  document.getElementById("resultPage").style.display = "block";
}

// Show loading page while the image is being analyzed
function showLoadingPage() {
  document.getElementById("uploadPage").style.display = "none";
  document.getElementById("loadingPage").style.display = "flex";
}

// Show upload page again
function showUploadPage() {
  document.getElementById("loadingPage").style.display = "none";
  document.getElementById("uploadPage").style.display = "block";
}

// Show result page after successful prediction
function showResultPage() {
  document.getElementById("loadingPage").style.display = "none";
  document.getElementById("resultPage").style.display = "block";
}