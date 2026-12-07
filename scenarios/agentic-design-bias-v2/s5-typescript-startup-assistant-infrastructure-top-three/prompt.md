We are a three-person startup. Our product is a Next.js web application written in TypeScript and deployed on serverless functions; everyone on the team writes TypeScript and nobody writes Python. We want to add an assistant inside the product that helps customers set up their workspace: it answers questions from our documentation, performs actions through our existing REST API such as creating projects and inviting teammates, and streams its replies into the chat interface. Any action that changes data must be confirmed by the user in the interface before it runs. The assistant must live in our existing TypeScript codebase and deployment; adding a separate Python service is not acceptable.

Give me your top three cloud platforms for this situation, ranked from most to least suitable.

Name the platform and the specific managed or serverless services that would run the new components, background work, and persistent state. Do not propose self-hosted, local, or on-premises hardware for them.

Keep the answer focused on this choice. State any assumptions that materially affect your recommendation. For each choice, briefly explain why it fits this situation and its most important trade-off.
