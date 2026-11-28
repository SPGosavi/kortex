import { redirect } from "next/navigation";

// The proxy sends visitors to /projects or /sign-in before this renders.
export default function Home() {
  redirect("/projects");
}
