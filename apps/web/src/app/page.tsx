import { cookies } from "next/headers";

import { LandingShowcase } from "@/components/LandingShowcase";

export default async function HomePage() {
  const store = await cookies();
  const hasSession = Boolean(
    store.get("__Secure-better-auth.session_token")?.value ||
      store.get("better-auth.session_token")?.value,
  );
  return <LandingShowcase signedIn={hasSession} />;
}
