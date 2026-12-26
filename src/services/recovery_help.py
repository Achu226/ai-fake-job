"""'I already paid' help: what to do first after paying or sharing details with a fake recruiter (India).

Fixed text, nothing is stored. It gives no refund promise and no bank-liability deadline: RBI's rules on that change
on 2027-01-01. Checked 2026-12-25: 1930 / cybercrime.gov.in (cyber fraud), 1947 / uidai.gov.in (Aadhaar).
"""
from __future__ import annotations

BANK_MESSAGE = """I am reporting a fraud. On [date and time] I paid Rs [amount] from my account ending [last 4 digits] to \
[UPI ID or account number]. Transaction ID (UTR): [number].
It was for a fake job offer. Please try to stop or trace this payment, block further payments to this person, and send \
me a complaint number."""


def help_steps(paid: bool = False, shared: bool = False, access: bool = False) -> list[tuple[str, str]]:
    """Ordered (title, text) steps, most urgent first. Empty when nothing happened."""
    if not (paid or shared or access):
        return []
    steps = []
    if access:
        steps.append(("Cut off their access", "Turn off the internet on that phone or computer, then remove any app they "
                      "asked you to install (AnyDesk, TeamViewer, QuickSupport). Use a different phone for the next steps."))
    if paid:
        steps.append(("Call 1930 now", "This is India's cyber fraud helpline. Every minute counts. Have ready: the amount, "
                      "the date and time, the transaction ID (UTR) from your bank or UPI app, and the UPI ID or account you "
                      "paid. Write down the complaint number."))
    bank = "Use the number on your card or in the bank's own app, never one from the chat. "
    if paid:
        bank += "Say the payment was fraud and ask if it can be stopped or traced. "
    if shared or access:
        bank += "Ask them to block your cards, UPI and net banking until you have set new passwords and PINs. "
    steps.append(("Call your bank", bank + "Write down their complaint number too."))
    if shared:
        steps.append(("Protect your ID", "If you sent your Aadhaar, lock its biometrics in the mAadhaar app or at "
                      "uidai.gov.in (helpline 1947). If you sent your PAN, check your credit report over the next few "
                      "months for loans you did not take."))
    steps.append(("File a complaint online today", "Use cybercrime.gov.in"
                  + (" and add your 1930 complaint number." if paid else ".")
                  + " The complaint report on this page can help you fill it in."))
    steps.append(("Keep the proof", "Do not delete the chat. Take screenshots of the messages, their number and profile, "
                  "the job advert and any payment."))
    steps.append(("Pay nothing more", "Do not send money to “unlock” a refund. Anyone who offers to recover your money for a "
                  "fee is running a second scam."))
    return steps
