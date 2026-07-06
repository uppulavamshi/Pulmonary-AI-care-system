const DEFAULT_API_PROTOCOL = "http";
const DEFAULT_API_PORT = "5000";
const DEV_API_PREFIX = "/api";

const getDefaultApiBaseUrl = () => {
  if (import.meta.env.DEV) {
    return DEV_API_PREFIX;
  }

  if (typeof window === "undefined") {
    return `${DEFAULT_API_PROTOCOL}://127.0.0.1:${DEFAULT_API_PORT}`;
  }

  const currentHostname = window.location.hostname || "127.0.0.1";
  const hostname =
    currentHostname === "localhost" ? "127.0.0.1" : currentHostname;
  return `${DEFAULT_API_PROTOCOL}://${hostname}:${DEFAULT_API_PORT}`;
};

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || getDefaultApiBaseUrl();

export const apiUrl = (path) => `${API_BASE_URL}${path}`;
