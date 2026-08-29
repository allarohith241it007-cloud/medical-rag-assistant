const questionInput = document.getElementById("question");
const askButton = document.getElementById("askButton");

const loading = document.getElementById("loading");

const answerCard = document.getElementById("answerCard");
const answerElement = document.getElementById("answer");

const sourcesCard = document.getElementById("sourcesCard");
const sourcesElement = document.getElementById("sources");

const uploadButton = document.getElementById("uploadButton");
const fileInput = document.getElementById("fileInput");
const uploadStatus = document.getElementById("uploadStatus");


// ============================================================
// ASK MEDICAL QUESTION
// ============================================================

askButton.addEventListener("click", async function () {

    const question = questionInput.value.trim();

    if (question === "") {
        alert("Please enter a medical question.");
        return;
    }

    // Show loading
    loading.classList.remove("hidden");

    // Hide previous results
    answerCard.classList.add("hidden");
    sourcesCard.classList.add("hidden");

    // Disable button
    askButton.disabled = true;
    askButton.textContent = "Searching...";


    try {

        // Send question to Flask backend
        const response = await fetch("http://127.0.0.1:5000/ask", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                question: question
            })

        });


        // Check response
        if (!response.ok) {
            throw new Error("Server error: " + response.status);
        }


        // Convert response to JSON
        const data = await response.json();


        // Display answer
        answerElement.textContent = data.answer;

        answerCard.classList.remove("hidden");


        // Display retrieved sources
        sourcesElement.innerHTML = "";


        if (data.sources && data.sources.length > 0) {

            data.sources.forEach(function (source, index) {

                const sourceDiv = document.createElement("div");

                sourceDiv.className = "source-item";

                sourceDiv.textContent =
                    "Source " + (index + 1) + ":\n\n" + source;

                sourcesElement.appendChild(sourceDiv);

            });

            sourcesCard.classList.remove("hidden");

        }


    } catch (error) {

        console.error(error);

        answerElement.textContent =
            "Unable to connect to the Medical RAG backend. " +
            "Please make sure the Flask server is running.";

        answerCard.classList.remove("hidden");

    }


    // Hide loading
    loading.classList.add("hidden");

    // Enable button
    askButton.disabled = false;
    askButton.textContent = "Ask Medical Assistant";

});


// ============================================================
// PRESS ENTER TO ASK QUESTION
// ============================================================

questionInput.addEventListener("keydown", function (event) {

    if (event.key === "Enter" && !event.shiftKey) {

        event.preventDefault();

        askButton.click();

    }

});


// ============================================================
// OPEN FILE SELECTOR
// ============================================================

uploadButton.addEventListener("click", function () {

    fileInput.click();

});


// ============================================================
// SELECT DOCUMENTS
// ============================================================

fileInput.addEventListener("change", function () {

    const files = fileInput.files;

    if (files.length === 0) {
        return;
    }


    let fileNames = [];

    for (let i = 0; i < files.length; i++) {

        fileNames.push(files[i].name);

    }


    uploadStatus.textContent =
        files.length +
        " document(s) selected: " +
        fileNames.join(", ");


    /*
       IMPORTANT:

       The actual document upload and processing
       will be connected to Flask later.

       For now, this only selects the files.
    */

});