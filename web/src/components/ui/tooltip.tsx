import * as T from "@radix-ui/react-tooltip";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export const TooltipProvider = T.Provider;

export function Tooltip({ content, children, side = "top", className }: {
  content: ReactNode; children: ReactNode; side?: "top" | "bottom" | "left" | "right"; className?: string;
}) {
  if (!content) return <>{children}</>;
  return (
    <T.Root delayDuration={200}>
      <T.Trigger asChild>{children}</T.Trigger>
      <T.Portal>
        <T.Content side={side} sideOffset={6}
          className={cn("z-50 max-w-sm rounded-lg border border-border bg-surface px-3 py-2 text-xs text-fg shadow-lg", className)}>
          {content}
        </T.Content>
      </T.Portal>
    </T.Root>
  );
}
