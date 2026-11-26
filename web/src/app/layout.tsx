import type { Metadata } from "next";
import Link from "next/link";

import "./globals.css";

export const metadata: Metadata = {
  title: "RESQ-X · Risk-aware ambulance dispatch (simulation)",
  description: "Research prototype: hospital-aware, risk-aware ambulance dispatch decision support on the Bengaluru road network.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>
        <header className="topbar">
          <div className="brand">
            RESQ-X <span>risk-aware dispatch decision support</span>
          </div>
          <nav>
            <Link href="/">Live simulation</Link>
            <Link href="/compare">Side by side</Link>
            <Link href="/results">Results</Link>
            <Link href="/model">AI model</Link>
            <Link href="/about">About</Link>
          </nav>
        </header>
        <div className="banner">
          SIMULATION · research prototype. Not connected to real ambulances, hospitals or patients. Road network is real
          (OpenStreetMap, Bengaluru); ambulances, hospital load and patients are simulated. A human dispatcher decides.
        </div>
        <main>{children}</main>
      </body>
    </html>
  );
}
