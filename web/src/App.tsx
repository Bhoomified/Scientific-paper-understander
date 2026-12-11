import { TooltipProvider } from "@/components/ui/tooltip";
import { useRoute } from "@/lib/router";
import { AppStateProvider } from "@/lib/state";
import { Evaluation } from "@/views/Evaluation";
import { ReviewM1 } from "@/views/ReviewM1";
import { ModelReviewsMenu } from "@/components/review/ModelReviewsMenu";
import { Landing } from "@/views/Landing";
import { Workspace } from "@/views/Workspace";
import { ThemeToggle } from "@/components/ThemeToggle";
import { navigate } from "@/lib/router";

function TopNav() {
  return (
    <nav className="flex items-center justify-between px-6 py-4" aria-label="Main">
      <button type="button" onClick={() => navigate("/")} className="flex items-center gap-2 font-semibold">
        <img src="/favicon.svg" alt="" className="h-7 w-7" />PaperTrace
      </button>
      <div className="flex items-center gap-2">
        <button type="button" onClick={() => navigate("/evaluation")} className="rounded-lg px-3 py-1.5 text-sm text-muted hover:bg-surface-2 hover:text-fg">Evaluation</button>
        <ModelReviewsMenu />
        <ThemeToggle />
      </div>
    </nav>
  );
}

export default function App() {
  const route = useRoute();
  return (
    <AppStateProvider>
      <TooltipProvider>
        {route.name === "paper" ? <div className="h-full"><Workspace paperId={route.id} /></div> : route.name === "review" ? <ReviewM1 /> : (
          <div className="min-h-full">
            {route.name === "home" && <TopNav />}
            {route.name === "home" ? <Landing /> : <Evaluation />}
          </div>
        )}
      </TooltipProvider>
    </AppStateProvider>
  );
}
