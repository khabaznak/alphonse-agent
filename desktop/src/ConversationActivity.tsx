import { useEffect, useState } from "react";
import { MascotImage } from "./SkillMascot";

export function ConversationActivity({ startedAt }: { startedAt?: number }) {
  const [mountedAt] = useState(() => Date.now());
  const start = startedAt ?? mountedAt;
  const [elapsed, setElapsed] = useState(() => Math.floor((Date.now() - start) / 1000));
  useEffect(() => {
    const update = () => setElapsed(Math.floor((Date.now() - start) / 1000));
    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [start]);
  return <div className="conversation-activity" role="status" aria-label="Alphonse is working. Your request is in progress.">
    <MascotImage state="pending" className="conversation-activity-mascot" />
    <div className="conversation-activity-body">
      <div className="conversation-activity-heading"><span className="conversation-activity-pulse" aria-hidden="true" />
        <strong>Alphonse is working</strong>
        <span className="conversation-activity-grid" aria-hidden="true">{Array.from({ length: 9 }, (_, index) => <i key={index} />)}</span>
        <span className="conversation-activity-time" aria-hidden="true">{Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2, "0")}</span>
      </div>
    </div>
  </div>;
}
