/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          DEFAULT: "#101B35",
          light: "#1A2742",
          deep: "#0B1220",
        },
        electric: {
          DEFAULT: "#3563E9",
          hover: "#2952CC",
        },
        tealaccent: {
          DEFAULT: "#16B8A6",
          dark: "#0F9485",
        },
        success: "#16A36A",
        warning: "#F2A93B",
        danger: "#E45151",
        surface: {
          light: "#FFFFFF",
          dark: "#121C30",
        },
        canvas: {
          light: "#F5F7FB",
          dark: "#0B1220",
        },
        ink: {
          DEFAULT: "#182238",
          muted: "#778196",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        display: ["Plus Jakarta Sans", "Inter", "system-ui", "sans-serif"],
      },
      boxShadow: {
        card: "0 1px 3px rgba(16, 27, 53, 0.06), 0 6px 18px rgba(16, 27, 53, 0.04)",
        elevated: "0 10px 30px rgba(16, 27, 53, 0.09)",
      },
    },
  },
  plugins: [],
};
