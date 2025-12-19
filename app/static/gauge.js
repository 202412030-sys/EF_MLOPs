if (typeof SCORE_NORMALIZED !== "undefined") {
    const needle = document.getElementById("needle");
    const arc = document.querySelector(".arc-active");

    // Clamp de seguridad para el score
    const score = Math.max(0, Math.min(SCORE_NORMALIZED, 1));

    // Arco (0–100%)
    arc.style.strokeDasharray = `${score * 100} 100`;

    // Aguja (calculamos el ángulo según el score)
    const angle = -90 + score * 180; // El rango de la aguja es de -90° a 90°

    // Animar la aguja
    needle.style.transition = "transform 1s ease-out"; // La transición de la aguja
    needle.style.transform = `rotate(${angle}deg)`; // Movimiento de la aguja

    // Color dinámico de la aguja según el score
    if (score < 0.33) {
        needle.style.stroke = "#FF3B30"; // Rojo para valores bajos
    } else if (score < 0.66) {
        needle.style.stroke = "#FFCC00"; // Amarillo para valores medios
    } else {
        needle.style.stroke = "#4CAF50"; // Verde para valores altos
    }
}