from main import Viewer, command, pg


class Monitor:
    def __init__(self):
        self.view = Viewer()
        self.clock = pg.time.Clock()
        self.paused = False

    def wait(self, env, q, episode, epsilon, loss, stopping):
        elapsed = 0
        while not stopping():
            for event in pg.event.get():
                cmd = command(event, self.view)
                if cmd in ("Menu", "Exit", "Stop & save"):
                    return True
                if cmd in ("Resume", "Pause"):
                    self.paused = not self.paused
                if cmd in ("+", "-"):
                    self.view.speed = max(1, min(30, self.view.speed+(1 if cmd == "+" else -1)))
            detail = "Replay warm-up" if loss is None else f"Loss  {loss:.4f}"
            self.view.draw(env, "Training", self.paused, q,
                           {"title": f"Episode {episode}    /    epsilon {epsilon:.3f}", "detail": detail})
            dt = self.clock.tick(60)
            if not self.paused:
                elapsed += dt
                if elapsed >= 1000/self.view.speed:
                    break
        return False

    def close(self):
        self.view.close()
