export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#111827",
        parchment: "#f6efe3",
        terracotta: "#c96f4a",
        moss: "#50624f",
        brass: "#bf9b30"
      },
      fontFamily: {
        display: ["Georgia", "serif"],
        body: ["'Segoe UI'", "sans-serif"]
      }
    }
  },
  plugins: []
};

