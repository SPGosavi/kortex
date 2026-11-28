import { getSessionCookie } from "better-auth/cookies";
import { NextResponse, type NextRequest } from "next/server";

// Optimistic gate: no session cookie → sign-in. The BFF still checks every
// request; this only saves a flash of an empty app screen.
export function proxy(request: NextRequest) {
  const hasSession = Boolean(getSessionCookie(request));
  const { pathname } = request.nextUrl;

  if (!hasSession && pathname !== "/sign-in") {
    const url = new URL("/sign-in", request.url);
    if (pathname !== "/") url.searchParams.set("next", pathname);
    return NextResponse.redirect(url);
  }
  if (hasSession && pathname === "/") {
    return NextResponse.redirect(new URL("/projects", request.url));
  }
  // A signed-in guest may open sign-in to upgrade (their session links the accounts).
  if (hasSession && pathname === "/sign-in" && !request.nextUrl.searchParams.has("upgrade")) {
    return NextResponse.redirect(new URL("/projects", request.url));
  }
  return NextResponse.next();
}

export const config = {
  // Skip the API, Next internals, and anything that looks like a file (icons, fonts).
  matcher: ["/((?!api|_next|.*\\..*).*)"],
};
