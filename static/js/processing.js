
    const params = new URLSearchParams(window.location.search);
    const mode = params.get("mode") === "protect" ? "protect" : "detect";

    const form = document.getElementById("processingForm");
    const detectionOptions = document.getElementById("detectionOptions");
    const button = document.getElementById("submitButton");
    const statusBox = document.getElementById("status");
    const resultPanel = document.getElementById("resultPanel");
    const resultBox = document.getElementById("result");

    const byId = id => document.getElementById(id);
    const navLink = document.querySelector(`nav a[href$="mode=${mode}"]`);
    if (navLink) navLink.setAttribute("aria-current", "page");
    function bindPreview(inputId, previewId, nameId, wrapId, emptyId) {
        const input = byId(inputId), video = byId(previewId);
        let objectURL;
        input.addEventListener("change", () => {
            if (objectURL) URL.revokeObjectURL(objectURL);
            const file = input.files[0];
            if (file) { objectURL = URL.createObjectURL(file); video.src = objectURL; }
            else { video.removeAttribute("src"); video.load(); }
            video.hidden = !file;
            byId(nameId).textContent = file ? file.name : "No file selected";
            if (wrapId) byId(wrapId).classList.toggle("hidden", !file);
            if (emptyId) byId(emptyId).hidden = !!file;
        });
    }
    bindPreview("video", "sourcePreview", "sourceName", null, "sourceEmpty");
    bindPreview("comparisonVideo", "comparisonPreview", "comparisonName", "comparisonPreviewWrap", null);
    if (mode === "protect") {
        byId("comparisonField").classList.add("hidden");
        document.getElementById("pageTitle").textContent = "Video Protection";
        document.getElementById("pageDescription").textContent =
            "Apply the experimental TaintedPixels protection pipeline.";
        detectionOptions.classList.add("hidden");
        button.textContent = "Run Experimental Protection";
    } else {
        document.getElementById("pageTitle").textContent = "Video Detection";
        document.getElementById("pageDescription").textContent =
            "Evaluate a video using NPR, DeepFake V2 or LipFD.";
        button.textContent = "Run Detection";
    }
    

    const detectorSelect = document.getElementById("detector");
    const framesInput = document.getElementById("frames");
    const lipfdNote = document.getElementById("lipfdNote");

    function updateDetectorOptions() {
        const isLipFD = detectorSelect.value === "lipfd";
        framesInput.disabled = isLipFD;

        if (isLipFD) {
            lipfdNote.classList.remove("hidden");
        } else {
            lipfdNote.classList.add("hidden");
        }
    }

    detectorSelect.addEventListener("change", updateDetectorOptions);
    updateDetectorOptions();

// A common, zero-based axis for both scores. Never alter detector outputs.
function renderScoreComparison(a, b) {
    if (![a,b].every(x => Number.isFinite(x) && x >= 0 && x <= 1)) {
        throw new Error("Detector returned an invalid mean score.");
    }
    const peak = Math.max(a,b);
    let axisMax = 1;
    if (peak > 0 && peak < 0.1) {
        const power = 10 ** Math.floor(Math.log10(peak));
        if (power > 0) {
            axisMax = Math.min(1, ([1,2,5,10].find(n => n * power >= peak) || 10) * power);
        }
    }
    const axisLabel = x => x === 0 ? "0" : x >= 0.1 ? x.toFixed(2) : x.toExponential(1);
    byId("scoreAxisMid").textContent = axisLabel(axisMax / 2);
    byId("scoreAxisMax").textContent = axisLabel(axisMax);
    byId("scoreScaleNote").textContent = "Shared linear axis: 0 to " + axisLabel(axisMax) + (axisMax < 1 ? " (zoomed score range, not the full 0–1 range)." : " (full score range).");
    for (const [id, score] of [["originalBar",a],["protectedBar",b]]) {
        const bar = byId(id);
        bar.style.width = Math.min(100, 100 * (score / axisMax)) + "%";
        bar.setAttribute("aria-label", "Mean fake score " + score.toExponential(4));
    }
    const signed = x => (x > 0 ? "+" : "") + x.toExponential(3);
    const relative = a > 0 ? ((b-a)/a)*100 : NaN;
    byId("relativeScoreChange").textContent = Number.isFinite(relative) ? (relative > 0 ? "+" : "") + (Math.abs(relative) >= 10000 ? relative.toExponential(2) : relative.toFixed(1)) + "%" : "N/A";
    byId("scoreDeltaNote").textContent = "Absolute score change: " + signed(b-a) + ". " + (a === 0 ? "Relative change is undefined for a zero baseline. " : !Number.isFinite(relative) ? "Relative change exceeds the numeric range. " : "") + "Display scaling only; detector thresholds are unchanged.";
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const file = document.getElementById("video").files[0];
    const comparisonFile =
        document.getElementById("comparisonVideo").files[0];

    if (!file) return;

    if (file.size > 500 * 1024 * 1024 ||
        (comparisonFile && comparisonFile.size > 500 * 1024 * 1024)) {
        statusBox.textContent = "Each file must be smaller than 500 MB.";
        return;
    }

    const detector = document.getElementById("detector").value;
    const frames = document.getElementById("frames").value;

    async function runDetection(videoFile) {
        const data = new FormData();
        data.append("file", videoFile);
        data.append("detector", detector);
        data.append("frames", frames);
        data.append("batch_size", "8");

        const response = await fetch("/detect", {
            method: "POST",
            body: data
        });

        const payload = await response.json();

        if (!response.ok) {
            throw new Error(payload.detail || "Detection failed.");
        }

        return payload;
    }

    button.disabled = true;
    byId("singleSummary").classList.add("hidden");
    byId("outputPreviewWrap").classList.add("hidden");
    byId("outputPreview").removeAttribute("src");
    byId("outputPreview").load();
    resultPanel.classList.add("hidden");
    document.getElementById("comparisonResults").classList.add("hidden");
    document.getElementById("downloadContainer").classList.add("hidden");

    try {
        let payload;

        if (mode === "protect") {
            const data = new FormData();
            data.append("file", file);

            statusBox.textContent = "Applying experimental protection...";

            const response = await fetch("/protect", {
                method: "POST",
                body: data
            });

            payload = await response.json();

            if (!response.ok) {
                throw new Error(payload.detail || "Protection failed.");
            }

            if (payload.output_filename) {
                const downloadButton =
                    document.getElementById("downloadButton");

                downloadButton.href =
                    `/protect/download/${encodeURIComponent(payload.output_filename)}`;

                downloadButton.download = payload.output_filename;
                byId("outputPreview").src = downloadButton.href;
                byId("outputPreviewWrap").classList.remove("hidden");

                document.getElementById("downloadContainer")
                    .classList.remove("hidden");
            }

            resultBox.textContent = JSON.stringify(payload, null, 2);

        } else if (comparisonFile) {
            statusBox.textContent = "Detecting original video...";

            const originalResult = await runDetection(file);

            statusBox.textContent = "Detecting comparison video...";

            const protectedResult = await runDetection(comparisonFile);

            function displayScore(value) {
                return Number(value).toExponential(3);
            }

            function displayRate(value) {
                return (Number(value) * 100).toFixed(1) + "%";
            }

            document.getElementById("originalScore").textContent =
                displayScore(originalResult.mean_fake_score);

            document.getElementById("protectedScore").textContent =
                displayScore(protectedResult.mean_fake_score);

            document.getElementById("originalRate").textContent =
                displayRate(originalResult.fake_rate);

            document.getElementById("protectedRate").textContent =
                displayRate(protectedResult.fake_rate);

            document.getElementById("originalBarValue").textContent =
                displayScore(originalResult.mean_fake_score);

            document.getElementById("protectedBarValue").textContent =
                displayScore(protectedResult.mean_fake_score);

            const originalScore = Number(originalResult.mean_fake_score);
            const protectedScore = Number(protectedResult.mean_fake_score);
            renderScoreComparison(originalScore, protectedScore);

            const originalRate = Number(originalResult.fake_rate);
            const protectedRate = Number(protectedResult.fake_rate);

            const scoreDirection =
                document.getElementById("scoreDirection");

            const classificationChange =
                document.getElementById("classificationChange");

            if (protectedScore < originalScore) {
                scoreDirection.textContent =
                    "The comparison video has a lower mean fake score.";
                
            } else if (protectedScore > originalScore) {
                scoreDirection.textContent =
                    "The comparison video has a higher mean fake score.";
                
            } else {
                scoreDirection.textContent =
                    "Both videos have the same mean fake score.";
                
            }

            if (originalRate === protectedRate) {
                classificationChange.textContent =
                    "Fake classification rate: unchanged (" +
                    (originalRate * 100).toFixed(1) + "%).";
            } else {
                classificationChange.textContent =
                    "Fake classification rate changed from " +
                    (originalRate * 100).toFixed(1) + "% to " +
                    (protectedRate * 100).toFixed(1) + "%.";
            } 
            document.getElementById("comparisonResults")
                .classList.remove("hidden");

            resultBox.textContent = JSON.stringify({
                original: originalResult,
                protected: protectedResult
            }, null, 2);

        } else {
            statusBox.textContent = "Running detection...";

            payload = await runDetection(file);
            const summary = byId("singleSummary");
            summary.replaceChildren();
            const table = document.createElement("dl");
            table.className = "result-list";
            for (const [label, value] of [["Mean fake score", Number(payload.mean_fake_score).toExponential(4)], ["Prediction", payload.prediction ?? "See raw response"]]) {
                const dt = document.createElement("dt"), dd = document.createElement("dd");
                dt.textContent = label; dd.textContent = value; table.append(dt,dd);
            }
            const details = document.createElement("details");
            details.className = "raw-results";
            const heading = document.createElement("summary");
            heading.textContent = "Detailed classification metrics (fake rate)";
            const rate = document.createElement("p");
            rate.textContent = "Fake rate: " + (Number(payload.fake_rate) * 100).toFixed(1) + "%";
            details.append(heading, rate);
            summary.append(table, details);
            summary.classList.remove("hidden");

            resultBox.textContent = JSON.stringify(payload, null, 2);
        }

        resultPanel.classList.remove("hidden");
        statusBox.textContent = "Processing completed successfully.";

    } catch (error) {
        statusBox.textContent = "Error: " + error.message;
    } finally {
        button.disabled = false;
    }
});

