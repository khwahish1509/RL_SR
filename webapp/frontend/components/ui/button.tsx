import { cn } from "@/lib/utils"

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
    variant?: 'default' | 'secondary' | 'outline' | 'ghost'
    size?: 'default' | 'sm' | 'lg'
}

export function Button({ className, variant = 'default', size = 'default', ...props }: ButtonProps) {
    return (
        <button
            className={cn(
                "inline-flex items-center justify-center rounded-md font-medium transition-colors",
                "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-offset-2",
                "disabled:pointer-events-none disabled:opacity-50",
                {
                    'default': "bg-blue-600 text-white hover:bg-blue-700",
                    'secondary': "bg-gray-200 text-gray-900 hover:bg-gray-300",
                    'outline': "border border-gray-300 bg-transparent hover:bg-gray-100",
                    'ghost': "hover:bg-gray-100"
                }[variant],
                {
                    'default': 'h-10 px-4 py-2',
                    'sm': 'h-9 px-3 text-sm',
                    'lg': 'h-11 px-8 text-lg'
                }[size],
                className
            )}
            {...props}
        />
    )
}
