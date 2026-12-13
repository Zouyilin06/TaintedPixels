
document.addEventListener("DOMContentLoaded", () => {
    if (window.lucide) {
        window.lucide.createIcons();
    }

    loadExperimentSummary();
});

async function loadExperimentSummary() {
    try {
        const response = await fetch("/api/experiment-summary");

        if (!response.ok) {
            throw new Error("Unable to load experiment data.");
        }

        const data = await response.json();

        if (data.status !== "success") {
            throw new Error("Invalid experiment summary.");
        }

        const setText = (id, value) => {
            const element = document.getElementById(id);
            if (element) element.textContent = value;
        };

        const formatScore = value => Number(value).toExponential(3);
        const formatDecimal = value => Number(value).toFixed(4);

        // Experiment overview
        setText("videoPairs", data.experiment.video_pairs);
        setText("detectorEvaluations", data.experiment.detector_evaluations);

        // NPR results
        const npr = data.detector_summary.npr;

        setText("nprOriginal", formatScore(npr.original.mean_fake_confidence));
        setText("nprProtected", formatScore(npr.protected.mean_fake_confidence));

        // DeepFake V2 results
        const v2 = data.detector_summary["deepfake-v2"];

        setText("v2Original", formatDecimal(v2.original.mean_fake_confidence));
        setText("v2Protected", formatDecimal(v2.protected.mean_fake_confidence));

        // ROC-AUC results
        const findAuc = (comparison, detector) =>
            data.roc_auc_summary.find(
                item =>
                    item.comparison === comparison &&
                    item.detector === detector
            );

        const ffppNpr = findAuc("FF++ Deepfakes", "NPR");
        const musetalkNpr = findAuc("MuseTalk", "NPR");

        if (ffppNpr) setText("ffppNprAuc", formatDecimal(ffppNpr.roc_auc));
        if (musetalkNpr) setText("musetalkNprAuc", formatDecimal(musetalkNpr.roc_auc));

        // Visual quality
        const visual = data.visual_quality;

        setText("visualPairs", visual.video_pairs);
        setText("visualFrames", visual.total_frames.toLocaleString());
        setText("visualPSNR", `${formatDecimal(visual.mean_psnr)} dB`);
        setText("visualSSIM", formatDecimal(visual.mean_ssim));

        // SyncNet exploratory evaluation
        const syncResults = data.syncnet_exploratory.results;

        const findSync = (version, shift) =>
            syncResults.find(
                item =>
                    item.version === version &&
                    item.audio_shift_ms === shift
            );

        [0, 200, 400].forEach(shift => {
            const original = findSync("original", shift);
            const protectedResult = findSync("protected", shift);

            if (original) {
                setText(
                    `syncOriginal${shift}`,
                    formatDecimal(original.mean_similarity)
                );
            }

            if (protectedResult) {
                setText(
                    `syncProtected${shift}`,
                    formatDecimal(protectedResult.mean_similarity)
                );
            }
        });

        // Optical flow
        const flow = data.optical_flow.results;

        setText("flowPairs", data.optical_flow.video_pairs);

        setText("flowOriginalMean", formatDecimal(flow.original.mean_flow));
        setText("flowProtectedMean", formatDecimal(flow.protected.mean_flow));

        setText("flowOriginalStd", formatDecimal(flow.original.std_flow));
        setText("flowProtectedStd", formatDecimal(flow.protected.std_flow));

        setText("flowOriginalP95", formatDecimal(flow.original.mean_p95_flow));
        setText("flowProtectedP95", formatDecimal(flow.protected.mean_p95_flow));

    } catch (error) {
        console.error("Experiment dashboard error:", error);

        document.querySelectorAll(
            "#videoPairs, #detectorEvaluations, #nprOriginal, " +
            "#nprProtected, #v2Original, #v2Protected, " +
            "#ffppNprAuc, #musetalkNprAuc, " +
            "#visualPairs, #visualFrames, #visualPSNR, #visualSSIM, " +
            "#syncOriginal0, #syncProtected0, " +
            "#syncOriginal200, #syncProtected200, " +
            "#syncOriginal400, #syncProtected400, " +
            "#flowPairs, #flowOriginalMean, #flowProtectedMean, " +
            "#flowOriginalStd, #flowProtectedStd, " +
            "#flowOriginalP95, #flowProtectedP95"
        ).forEach(element => {
            element.textContent = "Unavailable";
        });
    }
}

document.addEventListener("DOMContentLoaded", loadWindowsValidation);

async function loadWindowsValidation() {
    const container = document.getElementById("windowsMetrics");

    if (!container) return;

    try {
        const response = await fetch("/api/windows-validation");

        if (!response.ok) {
            throw new Error("Validation results unavailable");
        }

        const data = await response.json();

        container.replaceChildren();

        function addMetric(label, value) {
            const row = document.createElement("div");
            row.className = "metric-row";

            const name = document.createElement("span");
            name.textContent = label;

            const score = document.createElement("strong");
            score.textContent = value;

            row.append(name, score);
            container.appendChild(row);
        }

        const decimal = n => Number(n).toFixed(4);

        data.ffpp.forEach(item => {
            addMetric(
                item.detector + " FF++ ROC-AUC",
                decimal(item.roc_auc)
            );

            addMetric(
                item.detector + " FF++ accuracy",
                (Number(item.accuracy) * 100).toFixed(1) + "%"
            );
        });

        data.musetalk_auc.forEach(item => {
            addMetric(
                item.detector + " " +
                item.comparison + " ROC-AUC",
                decimal(item.roc_auc)
            );
        });

        data.paired.forEach(item => {
            addMetric(
                item.detector + " paired score change",
                Number(item.mean_change).toExponential(3)
            );

            addMetric(
                item.detector + " Wilcoxon p-value",
                Number(item.wilcoxon_p).toExponential(3)
            );
        });

        addMetric("Protection effectiveness", "Not established");

    } catch (error) {
        container.textContent = "Validation results unavailable";
        console.error(error);
    }
}



document.addEventListener("DOMContentLoaded", loadLipFDResults);

async function loadLipFDResults() {
    const container = document.getElementById("lipfdMetrics");

    if (!container) return;

    try {
        const response = await fetch("/api/lipfd-results");

        if (!response.ok) {
            throw new Error("LipFD results unavailable");
        }

        const data = await response.json();

        const all = data.statistics.find(
            x => x.subset === "all_25_pairs"
        );

        const remaining = data.statistics.find(
            x => x.subset === "remaining_22_pairs"
        );

        container.replaceChildren();

        function addMetric(label, value) {
            const row = document.createElement("div");
            row.className = "metric-row";

            const name = document.createElement("span");
            name.textContent = label;

            const score = document.createElement("strong");
            score.textContent = value;

            row.append(name, score);
            container.appendChild(row);
        }

        const decimal = n => Number(n).toFixed(4);
        const sci = n => Number(n).toExponential(3);
        const pct = n => (Number(n) * 100).toFixed(1) + "%";

        addMetric("Unprotected ROC-AUC",
                  decimal(all.unprotected_auc));

        addMetric("Protected ROC-AUC",
                  decimal(all.protected_auc));

        addMetric("ROC-AUC change",
                  "+" + decimal(
                      Number(all.protected_auc) -
                      Number(all.unprotected_auc)
                  ));

        addMetric("Pairs with increased scores",
                  all.increased + "/" + all.pairs);

        addMetric("Wilcoxon p-value",
                  sci(all.wilcoxon_p));

        addMetric("Remaining 22 pairs: increased",
                  remaining.increased + "/" + remaining.pairs);

        addMetric("Remaining 22 pairs: p-value",
                  sci(remaining.wilcoxon_p));

        data.groups.forEach(group => {
            addMetric(
                group.group + " mean fake score",
                sci(group.mean_fake_score)
            );

            addMetric(
                group.group + " fake rate",
                pct(group.fake_rate)
            );
        });

        addMetric("Classification threshold", "0.5");

        addMetric("Operational effectiveness",
                  "Not established");

    } catch (error) {
        container.textContent = "LipFD results unavailable";
        console.error(error);
    }
}
