import * as S from "@radix-ui/react-select";
import { Check, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

export interface SelectOption { value: string; label: string; help?: string; disabled?: boolean; reason?: string }

/** Dropdown whose unavailable options stay visible, greyed out, with the reason underneath. */
export function Select({ value, onChange, options, label, id, className }: {
  value: string; onChange: (v: string) => void; options: SelectOption[]; label: string; id?: string; className?: string;
}) {
  const current = options.find((o) => o.value === value);
  return (
    <S.Root value={value} onValueChange={onChange}>
      <S.Trigger id={id} aria-label={label}
        className={cn("flex h-10 w-full items-center justify-between gap-2 rounded-lg border border-border bg-surface px-3 text-left text-sm hover:bg-surface-2", className)}>
        <S.Value placeholder="Choose…">{current?.label}</S.Value>
        <S.Icon><ChevronDown className="h-4 w-4 text-muted" aria-hidden /></S.Icon>
      </S.Trigger>
      <S.Portal>
        <S.Content position="popper" sideOffset={4}
          className="z-50 max-h-80 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-xl border border-border bg-surface p-1 shadow-xl">
          <S.Viewport>
            {options.map((o) => (
              <S.Item key={o.value} value={o.value} disabled={o.disabled}
                className="relative flex cursor-pointer select-none flex-col rounded-lg py-2 pl-8 pr-3 text-sm outline-none data-[disabled]:cursor-not-allowed data-[disabled]:opacity-50 data-[highlighted]:bg-surface-2">
                <S.ItemIndicator className="absolute left-2 top-2.5"><Check className="h-4 w-4 text-accent" aria-hidden /></S.ItemIndicator>
                <S.ItemText>{o.label}</S.ItemText>
                {(o.disabled ? o.reason : o.help) && (
                  <span className="text-xs text-muted">{o.disabled ? `Unavailable: ${o.reason}` : o.help}</span>
                )}
              </S.Item>
            ))}
          </S.Viewport>
        </S.Content>
      </S.Portal>
    </S.Root>
  );
}
