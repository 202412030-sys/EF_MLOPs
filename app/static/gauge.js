console.log("gauge.js cargado");
document.addEventListener("DOMContentLoaded", () => {

    // Validación de variable inyectada desde Flask
    if (typeof SCORE_NORMALIZED === "undefined") {
        console.warn("SCORE_NORMALIZED no definido");
        return;
    }

    const needle = document.getElementById("needle");
    const arc = document.querySelector(".arc-active");

    if (!needle || !arc) {
        console.error("SVG del velocímetro no encontrado");
        return;
    }

    // Clamp de seguridad
    const score = Math.max(0, Math.min(SCORE_NORMALIZED, 1));

    // Animación progresiva (tipo Speedtest)
    let current = 0;
    const target = score;
    const step = 0.01;

    function animate() {
        if (current >= target) {
            current = target;
        } else {
            current += step;
        }

        // Arco
        arc.style.strokeDasharray = ${current * 100} 100;

        // Aguja (-90° → +90°)
        const angle = -90 + current * 180;
        needle.style.transform = rotate(${angle}deg);

        // Color dinámico
        if (current < 0.33) {
            needle.style.stroke = "#FF3B30";
        } else if (current < 0.66) {
            needle.style.stroke = "#FFCC00";
        } else {
            needle.style.stroke = "#4CAF50";
        }

        if (current < target) {
            requestAnimationFrame(animate);
        }
    }

    animate();
});