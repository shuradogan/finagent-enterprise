// Thin client for the FinAgent API. In production the gateway injects X-Customer-Id
// after authentication; the demo lets you pick a customer.
async function call(path, customerId, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Customer-Id": customerId },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return res.json();
}

export const sendMessage = (customerId, sessionId, message) =>
  call("/v1/chat", customerId, { session_id: sessionId, message });

export const confirmAction = (customerId, sessionId, actionId, approve) =>
  call("/v1/confirm", customerId, { session_id: sessionId, action_id: actionId, approve });
