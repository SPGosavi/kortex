import { getSessionCookie } from "better-auth/cookies";
import { NextResponse, type NextRequest } from "next/server";

const STALE_COOKIES = [
  "better-auth.session_token",
  "better-auth.session_data",
  "__Secure-better-auth.session_token",
  "__Secure-better-auth.session_data",
];

// Optimistic gate: no session cookie → sign-in. The BFF still checks every
// request; this only saves a flash of an empty app screen.
export function proxy(request: NextRequest) {
  const proto = request.headers.get("x-forwarded-proto")?.split(",")[0]?.trim();
  const isHttps = request.nextUrl.protocol === "https:" || proto === "https";
  // On HTTPS, Better Auth prefixes session cookies with `__Secure-`; ignore an
  // unprefixed cookie left over from local `http://localhost:3000` dev runs.
  const hasSession = isHttps
    ? Boolean(request.cookies.get("__Secure-better-auth.session_token")?.value)
    : Boolean(getSessionCookie(request));
  const { pathname, searchParams } = request.nextUrl;

  if (pathname === "/sign-in" && searchParams.has("expired")) {
    const res = NextResponse.next();
    for (const name of STALE_COOKIES) {
      if (request.cookies.has(name)) {
        res.cookies.set(name, "", {
          path: "/",
          maxAge: 0,
          httpOnly: true,
          sameSite: "lax",
          secure: isHttps || name.startsWith("__Secure-"),
        });
      }
    }
    return res;
  }

  if (!hasSession && pathname !== "/sign-in") {
    const url = new URL("/sign-in", request.url);
    if (pathname !== "/") url.searchParams.set("next", pathname);
    return NextResponse.redirect(url);
  }
  if (hasSession && pathname === "/") {
    return NextResponse.redirect(new URL("/projects", request.url));
  }
  // A signed-in guest may open sign-in to upgrade (their session links the accounts).
  if (hasSession && pathname === "/sign-in" && !searchParams.has("upgrade")) {
    return NextResponse.redirect(new URL("/projects", request.url));
  }
  return NextResponse.next();
}

export const config = {
  // Skip the API, Next internals, and anything that looks like a file (icons, fonts).
  matcher: ["/((?!api|_next|.*\\..*).*)"],
};
