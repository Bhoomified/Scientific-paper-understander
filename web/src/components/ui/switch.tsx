import * as S from "@radix-ui/react-switch";

export function Switch({ checked, onChange, disabled, id, label }: {
  checked: boolean; onChange: (v: boolean) => void; disabled?: boolean; id?: string; label: string;
}) {
  return (
    <S.Root id={id} checked={checked} onCheckedChange={onChange} disabled={disabled} aria-label={label}
      className="relative h-6 w-11 shrink-0 rounded-full bg-surface-2 ring-1 ring-border transition-colors data-[state=checked]:bg-accent disabled:cursor-not-allowed disabled:opacity-50">
      <S.Thumb className="block h-5 w-5 translate-x-0.5 rounded-full bg-white shadow transition-transform duration-150 data-[state=checked]:translate-x-[22px]" />
    </S.Root>
  );
}
