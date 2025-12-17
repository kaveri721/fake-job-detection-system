const API_URL = "http://localhost:8000";

// DOM Elements
const predictionForm = document.getElementById("predictionForm");
const jobDescription = document.getElementById("jobDescription");
const charCount = document.getElementById("charCount");
const loadingIndicator = document.getElementById("loadingIndicator");
const resultsSection = document.getElementById("resultsSection");
const resultCard = document.getElementById("resultCard");
const classification = document.getElementById("classification");
const confidence = document.getElementById("confidence");
const processingTime = document.getElementById("processingTime");
const warningBox = document.getElementById("warningBox");
const flagButton = document.getElementById("flagButton");
const flagForm = document.getElementById("flagForm");
const cancelFlagButton = document.getElementById("cancelFlagButton");
const exampleButton = document.getElementById("exampleButton");

// Example fake job
const exampleFakeJob = `
WORK FROM HOME - EARN $5000 WEEKLY!!!
No experience needed! 
Make unlimited money in your spare time. Just send us your bank details and SS number for verification. 
This is NOT a scam. We're a legitimate company expanding to your area.
Western Union transfers accepted. Guaranteed income.
Send resume with personal information to: scammer@fake.com
URGENT: Limited spots available!
`;

// Character counter
jobDescription.addEventListener("input", () => {
    charCount.textContent = jobDescription.value.length;
});

// Example button
exampleButton.addEventListener("click", () => {
    jobDescription.value = exampleFakeJob;
    charCount.textContent = jobDescription.value.length;
});

// Main prediction form
predictionForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    
    const description = jobDescription.value.trim();
    
    if (!description) {
        alert("Please enter a job description");
        return;
    }
    
    // Show loading, hide results
    loadingIndicator.style.display = "flex";
    resultsSection.style.display = "none";
    
    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ description })
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || "Prediction failed");
        }
        
        const result = await response.json();
        displayResults(result);
        
    } catch (error) {
        loadingIndicator.style.display = "none";
        alert(`Error: ${error.message}`);
    }
});

// Display results
function displayResults(result) {
    loadingIndicator.style.display = "none";
    resultsSection.style.display = "block";
    
    // Update result card styling
    const isReal = result.classification === "Real";
    resultCard.className = isReal ? "result-card real" : "result-card fake";
    resultCard.innerHTML = `
        <div class="result-header">
            <div class="result-icon">${isReal ? "✅" : "⛔"}</div>
            <div class="result-info">
                <h3>${result.classification}</h3>
                <p>Confidence: ${result.confidence}%</p>
            </div>
        </div>
        ${result.confidence < 70 ? '<div class="warning-box">⚠️ Low confidence result. Please verify independently.</div>' : ""}
        <p class="processing-time">Processing time: ${result.processing_time}s</p>
    `;
    
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: "smooth" });
    
    // Reset flag form
    flagForm.style.display = "none";
    flagButton.style.display = "block";
}

// Flag button
flagButton.addEventListener("click", () => {
    flagButton.style.display = "none";
    flagForm.style.display = "block";
});

cancelFlagButton.addEventListener("click", () => {
    flagForm.style.display = "none";
    flagButton.style.display = "block";
});

// Submit flag
flagForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    
    const flagData = {
        description: jobDescription.value,
        reason: document.getElementById("flagReason").value,
        comment: document.getElementById("flagComment").value,
        email: document.getElementById("flagEmail").value
    };
    
    try {
        const response = await fetch(`${API_URL}/flag`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(flagData)
        });
        
        if (!response.ok) throw new Error("Failed to flag post");
        
        const result = await response.json();
        alert(result.message);
        flagForm.style.display = "none";
        flagButton.style.display = "block";
        flagForm.reset();
        
    } catch (error) {
        alert(`Error: ${error.message}`);
    }
});
