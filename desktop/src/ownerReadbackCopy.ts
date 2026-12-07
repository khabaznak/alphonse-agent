export function ownerReadbackCopy() {
  const locale = typeof navigator === "undefined" ? "en" : navigator.language;
  return locale?.split("-")[0].toLowerCase() === "es" ? {
    language: "es",
    title: "Comprobando la acción anterior",
    guidance: "Puedes continuar la conversación mientras Alphonse comprueba el estado actual.",
    review: "Revisar el estado de la solicitud",
    stop: "Detener comprobación",
    busy: "Deteniendo…",
    confirm: "¿Detener esta comprobación?",
    consequence: "Alphonse dejará de comprobar el estado actual. El resultado de la acción anterior seguirá sin confirmarse.",
    stopping: "Deteniendo la comprobación. El resultado de la acción anterior sigue sin confirmarse.",
    keep: "Continuar comprobación",
  } : {
    language: "en",
    title: "Checking the earlier action",
    guidance: "You can continue the conversation while Alphonse checks the current state.",
    review: "Review request status",
    stop: "Stop check",
    busy: "Stopping…",
    confirm: "Stop this check?",
    consequence: "Alphonse will stop checking the current state. The earlier action’s outcome will remain unconfirmed.",
    stopping: "Stopping the check. The earlier action’s outcome remains unconfirmed.",
    keep: "Continue checking",
  };
}
