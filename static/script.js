// Get HTML elements

const form = document.getElementById("creditForm");

const predictBtn = document.getElementById("predictBtn");

const buttonText = document.getElementById("buttonText");

const errorMessage = document.getElementById("errorMessage");

const incomeInput = document.getElementById("person_income");

const loanInput = document.getElementById("loan_amnt");

const ratioInput = document.getElementById("loan_percent_income");

let currentRequest = null;


// =============================================
// 1. Check Model Health
// =============================================

async function checkHealth() {

    const status = document.getElementById("modelStatus");
    const dot = document.getElementById("statusDot");

    try {

        const response = await fetch("/health");

        const data = await response.json();

        if (response.ok && data.model_loaded) {

            status.textContent = "Model Online";
            dot.className = "online";

        } else {

            status.textContent = "Model Offline";
            dot.className = "offline";
        }

    } catch (error) {

        status.textContent = "Server Offline";
        dot.className = "offline";
    }
}

checkHealth();


// =============================================
// 2. Calculate Loan to Income Ratio
// =============================================

function calculateRatio() {

    const income = incomeInput.valueAsNumber;

    const loanAmount = loanInput.valueAsNumber;

    if (income > 0 && loanAmount > 0) {

        const ratio = loanAmount / income;

        // Display as percentage
        ratioInput.value = (ratio * 100).toFixed(2) + "%";

        // Return decimal value for model
        return Math.round((ratio + Number.EPSILON) * 100) / 100;

    } else {

        ratioInput.value = "";

        return null;
    }
}

incomeInput.addEventListener("input", calculateRatio);

loanInput.addEventListener("input", calculateRatio);


// =============================================
// 3. Get Numeric and Categorical Values
// =============================================

function getNumber(id) {

    return document.getElementById(id).valueAsNumber;
}


function getValue(id) {

    return document.getElementById(id).value;
}


// =============================================
// 4. Prepare Model Input
// =============================================

function getInputData() {

    return {

        person_age: getNumber("person_age"),

        person_income: getNumber("person_income"),

        person_home_ownership: getValue(
            "person_home_ownership"
        ),

        person_emp_length: getNumber(
            "person_emp_length"
        ),

        loan_intent: getValue("loan_intent"),

        loan_grade: getValue("loan_grade"),

        loan_amnt: getNumber("loan_amnt"),

        loan_int_rate: getNumber("loan_int_rate"),

        loan_percent_income: calculateRatio(),

        cb_person_default_on_file: getValue(
            "cb_person_default_on_file"
        ),

        cb_person_cred_hist_length: getNumber(
            "cb_person_cred_hist_length"
        )
    };
}


// =============================================
// 5. Input Validation
// =============================================

function validateData(data) {

    const numericFields = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length"
    ];

    for (const field of numericFields) {

        if (!Number.isFinite(data[field])) {

            return "Please enter valid numeric values.";
        }
    }

    if (data.person_age < 18 || data.person_age > 100) {

        return "Age must be between 18 and 100.";
    }

    if (data.person_income <= 0) {

        return "Annual income must be greater than zero.";
    }

    if (data.loan_amnt <= 0) {

        return "Loan amount must be greater than zero.";
    }

    if (data.person_emp_length > data.person_age) {

        return "Employment length cannot exceed age.";
    }

    if (data.cb_person_cred_hist_length > data.person_age) {

        return "Credit history cannot exceed age.";
    }

    return null;
}


// =============================================
// 6. Send Data to FastAPI
// =============================================

form.addEventListener("submit", async function (event) {

    event.preventDefault();

    errorMessage.textContent = "";

    const inputData = getInputData();

    const validationError = validateData(inputData);

    if (validationError) {

        errorMessage.textContent = validationError;

        return;
    }

    const controller = new AbortController();

    currentRequest = controller;

    const timeout = setTimeout(() => {
        controller.abort();
    }, 30000);

    try {

        predictBtn.disabled = true;

        buttonText.textContent = "Analyzing Credit Risk...";

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(inputData),

            signal: controller.signal

        });

        const result = await response.json();

        if (currentRequest !== controller) {
            return;
        }

        if (!response.ok) {

            if (Array.isArray(result.detail)) {

                const message = result.detail
                    .map(item => item.loc.at(-1) + " - " + item.msg)
                    .join(", ");

                throw new Error(message);
            }

            throw new Error(
                result.detail || "Prediction failed."
            );
        }

        displayResult(result);

        checkHealth();

    } catch (error) {

        if (currentRequest !== controller) {
            return;
        }

        if (error.name === "AbortError") {

            errorMessage.textContent =
                "Request timed out. Please try again.";

        } else {

            errorMessage.textContent =
                "Unable to generate prediction. " + error.message;
        }

    } finally {

        clearTimeout(timeout);

        if (currentRequest === controller) {

            currentRequest = null;

            predictBtn.disabled = false;

            buttonText.textContent = "Assess Credit Risk";
        }
    }
});


// =============================================
// 7. Display Prediction Result
// =============================================

function displayResult(result) {

    const score = result.risk_score;

    const prediction = result.prediction;

    const threshold = result.threshold;

    if (
        !Number.isFinite(score) ||
        score < 0 ||
        score > 1 ||
        !Number.isFinite(threshold) ||
        threshold < 0 ||
        threshold > 1 ||
        ![0, 1].includes(prediction)
    ) {

        throw new Error("Invalid model response.");
    }

    const gauge = document.getElementById("gaugeProgress");

    const scoreText = document.getElementById("scoreText");

    const category = document.getElementById("riskCategory");

    const description = document.getElementById(
        "riskDescription"
    );

    const marker = document.getElementById(
        "thresholdMarker"
    );


    // Update gauge

    gauge.setAttribute(
        "stroke-dasharray",
        `${score * 100} 100`
    );

    scoreText.textContent = score.toFixed(4);


    // Show threshold marker

    marker.setAttribute(
        "transform",
        `rotate(${threshold * 180} 160 155)`
    );

    marker.setAttribute("visibility", "visible");


    // Update result details

    document.getElementById(
        "thresholdValue"
    ).textContent = threshold;

    document.getElementById(
        "predictionValue"
    ).textContent = prediction;


    // Low risk customer

    if (prediction === 0) {

        category.textContent = "Low Risk";

        category.style.color = "#98e9ce";

        gauge.setAttribute("stroke", "#98e9ce");

        scoreText.style.fill = "#98e9ce";

        description.textContent =
            "The applicant's risk score is below the model's decision threshold.";

    } else {

        // High risk customer

        category.textContent = "High Risk";

        category.style.color = "#ffb38a";

        gauge.setAttribute("stroke", "#ffb38a");

        scoreText.style.fill = "#ffb38a";

        description.textContent =
            "The model has identified elevated credit risk. Further review is recommended.";
    }


    // Scroll to result on mobile

    if (window.innerWidth <= 1000) {

        document.getElementById("resultCard")
            .scrollIntoView({

                behavior: "smooth",
                block: "center"

            });
    }
}


// =============================================
// 8. Load Example Data
// =============================================

document.getElementById("sampleBtn")
    .addEventListener("click", function () {

        resetResult();

        const sampleData = {

            person_age: 25,

            person_income: 50000,

            person_home_ownership: "RENT",

            person_emp_length: 3,

            loan_intent: "EDUCATION",

            loan_grade: "B",

            loan_amnt: 10000,

            loan_int_rate: 11.5,

            cb_person_default_on_file: "N",

            cb_person_cred_hist_length: 4

        };

        for (const key in sampleData) {

            document.getElementById(key).value =
                sampleData[key];
        }

        calculateRatio();

    });


// =============================================
// 9. Reset Prediction
// =============================================

function resetResult() {

    if (currentRequest) {

        currentRequest.abort();

        currentRequest = null;
    }

    predictBtn.disabled = false;

    buttonText.textContent = "Assess Credit Risk";

    errorMessage.textContent = "";

    document.getElementById(
        "scoreText"
    ).textContent = "—";

    document.getElementById(
        "scoreText"
    ).style.fill = "#98e9ce";

    document.getElementById(
        "gaugeProgress"
    ).setAttribute("stroke-dasharray", "0 100");

    document.getElementById(
        "thresholdMarker"
    ).setAttribute("visibility", "hidden");

    document.getElementById(
        "riskCategory"
    ).textContent = "Awaiting assessment";

    document.getElementById(
        "riskCategory"
    ).style.color = "white";

    document.getElementById(
        "riskDescription"
    ).textContent =
        "Complete the applicant details to generate a credit risk assessment.";

    document.getElementById(
        "thresholdValue"
    ).textContent = "—";

    document.getElementById(
        "predictionValue"
    ).textContent = "—";
}


document.getElementById("resetBtn")
    .addEventListener("click", function () {

        form.reset();

        resetResult();

    });


// Clear previous prediction when input changes

form.addEventListener("input", resetResult);


// =============================================
// 10. Decorative Wave Design
// =============================================

const waves = document.getElementById("waves");

for (let i = 0; i < 28; i++) {

    const path = document.createElementNS(
        "http://www.w3.org/2000/svg",
        "path"
    );

    path.setAttribute(
        "d",
        `M-10 ${32 + i * 3}
         C130 ${125 - i * 4}
         235 ${-86 + i * 8}
         410 ${50 + i * 2}`
    );

    path.setAttribute("fill", "none");

    path.setAttribute("stroke", "#81e8c1");

    path.setAttribute("stroke-width", "1");

    path.setAttribute("opacity", 0.65 - i * 0.018);

    waves.appendChild(path);
}