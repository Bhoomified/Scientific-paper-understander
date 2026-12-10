import { Moon, Sun } from "lucide-react";
import { useState } from "react";
import { THEME_KEY } from "@/lib/storage";
import { Button } from "./ui/button";

export function ThemeToggle() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const toggle = () => {
    const next = !dark;
    document.documentElement.classList.toggle("dark", next);
    try { window.localStorage.setItem(THEME_KEY, next ? "dark" : "light"); } catch { /* ignore */ }
    setDark(next);
  };
  return (
    <Button variant="ghost" size="icon" onClick={toggle} aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}>
      {dark ? <Sun className="h-4 w-4" aria-hidden /> : <Moon className="h-4 w-4" aria-hidden />}
    </Button>
  );
}
